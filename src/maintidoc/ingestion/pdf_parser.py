"""Extraction du texte, des tableaux et des figures d'un manuel PDF."""

import hashlib
from pathlib import Path

import pymupdf
from llama_index.core import Document
from llama_index.core.schema import TextNode
from llama_index.readers.file import PyMuPDFReader

from maintidoc import config
from maintidoc.ingestion.chunking import decouper
from maintidoc.ingestion.image_extractor import extraire_figures

# Glyphes de ligature (ﬁ, ﬂ…) : développés pour que « ﬁche » se cherche comme « fiche ».
LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)


def sans_ligatures(texte: str) -> str:
    return texte.translate(LIGATURES)


def markdown_tableau(lignes):
    def ligne(cellules):
        return (
            "| "
            + " | ".join(
                (c or "").replace("\n", " ").replace("|", "\\|") for c in cellules
            )
            + " |"
        )

    return "\n".join(
        [
            ligne(lignes[0]),
            ligne(["---"] * len(lignes[0])),
            *[ligne(r) for r in lignes[1:]],
        ]
    )


def extraire_tableaux(page, metadata, nom_pdf):
    """Tableaux de la page en blocs Markdown de 15 lignes, et leurs zones."""
    numero = metadata["page"]
    tableaux, zones = [], []
    for index, tableau in enumerate(
        page.find_tables(strategy="lines_strict", use_layout=False).tables,
        start=1,
    ):
        lignes = [[sans_ligatures(c) if c else c for c in r] for r in tableau.extract()]
        if not lignes or not lignes[0]:
            continue
        # Le détecteur peut ajouter une colonne de séparation entièrement vide.
        colonnes = [
            i
            for i in range(len(lignes[0]))
            if any((r[i] or "").strip() for r in lignes)
        ]
        lignes = [[r[i] for i in colonnes] for r in lignes]
        if not colonnes:
            continue
        zones.append(pymupdf.Rect(tableau.bbox))
        # Les lignes/colonnes restent dans le payload de Qdrant.
        corps = lignes[1:] or [[]]
        for debut in range(0, len(corps), 15):
            bloc = [lignes[0], *[r for r in corps[debut : debut + 15] if r]]
            tableaux.append(
                TextNode(
                    text=f"Tableau {index}, {nom_pdf}, page {numero}.\n"
                    + markdown_tableau(bloc),
                    metadata={
                        **metadata,
                        "type": "tableau",
                        "tableau": index,
                        "lignes": bloc,
                        "ligne_debut": debut + 1,
                        "bbox": list(tableau.bbox),
                    },
                )
            )
    return tableaux, zones


# En deçà, la page est considérée comme scannée : son texte vient de l'OCR.
OCR_MIN_CARACTERES = 20


def texte_ocr(page) -> str:
    """Texte d'une page scannée, reconnu localement par Tesseract (OCR_LANGUES)."""
    dossier = config.dossier_tessdata()
    manquants = [
        f"{langue}.traineddata"
        for langue in config.OCR_LANGUES.split("+")
        if not (dossier / f"{langue}.traineddata").is_file()
    ]
    if manquants:
        raise FileNotFoundError(
            f"OCR ignoré : {', '.join(manquants)} absent de {dossier}. "
            "Les pages scannées restent sans texte."
        )
    texte = page.get_textpage_ocr(
        language=config.OCR_LANGUES,
        dpi=config.OCR_DPI,
        full=True,
        tessdata=str(dossier),
    )
    return sans_ligatures(page.get_text(textpage=texte)).strip()


def extraire_pdf(pdf: Path) -> list:
    # Le lecteur et les documents LlamaIndex conservent une entrée par page.
    pages = PyMuPDFReader().load_data(file_path=pdf)
    empreinte = hashlib.sha256(pdf.read_bytes()).hexdigest()[:12]
    dossier = config.dossier("figures") / f"{pdf.stem}_{empreinte}"
    dossier.mkdir(parents=True, exist_ok=True)
    documents, figures, tableaux = [], [], []
    avertir = True
    with pymupdf.open(pdf) as manuel:
        for numero, page in enumerate(manuel, start=1):
            metadata = {"source": pdf.name, "page": numero, "type": "texte"}
            texte = sans_ligatures(pages[numero - 1].text).strip()
            metadata_texte = metadata
            if len(texte) < OCR_MIN_CARACTERES:
                try:
                    reconnu = texte_ocr(page)
                except FileNotFoundError as erreur:
                    if avertir:
                        print(f"{pdf.name} : {erreur}", flush=True)
                        avertir = False
                    reconnu = ""
                if len(reconnu) > len(texte):
                    texte, metadata_texte = reconnu, {**metadata, "ocr": True}
            if texte:
                documents.append(Document(text=texte, metadata=metadata_texte))
            tableaux_page, zones_tableaux = extraire_tableaux(page, metadata, pdf.name)
            tableaux.extend(tableaux_page)
            figures.extend(extraire_figures(page, metadata, dossier, zones_tableaux))
    return decouper(documents) + tableaux + figures
