"""Indexation complète : extraction, descriptions visuelles, BGE-M3, CLIP et Qdrant."""

from uuid import uuid4

from llama_index.core.schema import TextNode

from maintidoc import config
from maintidoc.embeddings.image_encoder import encoder_images
from maintidoc.embeddings.text_encoder import embeddings
from maintidoc.ingestion.manifeste import lire_manifeste, metadonnees_document
from maintidoc.ingestion.pdf_parser import extraire_pdf
from maintidoc.models.vlm import decrire_image
from maintidoc.retrieval.vector_store import (
    base_documentaire,
    base_figures,
    etat_index,
    preparer_stockage,
    publier_index,
)


def main():
    pdfs = sorted(config.dossier("documents").glob("*.pdf"))
    if not pdfs:
        raise ValueError(
            "Ajoute un manuel PDF dans data/documents, ou importe-le depuis Streamlit."
        )
    # Lu avant tout calcul : un manifeste invalide arrête l'indexation aussitôt.
    manifeste = lire_manifeste()
    preparer_stockage()
    ancien = etat_index()
    ancienne_version = ancien["version"] if ancien else None
    noeuds = []
    for pdf in pdfs:
        print(f"Extraction LlamaIndex : {pdf.name}", flush=True)
        document = metadonnees_document(pdf, manifeste)
        for noeud in extraire_pdf(pdf):
            # Famille, équipement, version et droits suivent chaque élément indexé.
            noeud.metadata.update(document)
            noeuds.append(noeud)
    if not noeuds:
        raise ValueError("Aucun texte, tableau ni figure extrait : vérifier les PDF.")
    version = uuid4().hex
    textes = [n for n in noeuds if n.metadata["type"] != "figure"]
    figures = [n for n in noeuds if n.metadata["type"] == "figure"]
    base, images = base_documentaire(), base_figures()
    modele = embeddings()
    compteurs = {
        "passages": sum(n.metadata["type"] == "texte" for n in textes),
        "tableaux": len(
            {
                (n.metadata["source"], n.metadata["page"], n.metadata["tableau"])
                for n in textes
                if n.metadata["type"] == "tableau"
            }
        ),
        "figures": len(figures),
    }
    try:
        for index, figure in enumerate(figures, start=1):
            description = decrire_image(config.DATA / figure.metadata["image"])
            textes.append(
                TextNode(
                    text="Description visuelle générée, à confirmer avec le manuel :\n"
                    + description,
                    metadata={**figure.metadata, "description": description},
                )
            )
            print(f"Descriptions visuelles : {index}/{len(figures)}", flush=True)
        for debut in range(0, len(textes), 16):
            lot = textes[debut : debut + 16]
            vecteurs = modele.get_text_embedding_batch([n.get_content() for n in lot])
            for i, (noeud, vecteur) in enumerate(zip(lot, vecteurs)):
                noeud.id_ = f"{version}_texte_{debut + i}"
                noeud.metadata["version"] = version
                noeud.embedding = vecteur
            base.ajouter(lot)
            print(
                f"Texte, tableaux et descriptions : {debut + len(lot)}/{len(textes)}",
                flush=True,
            )
        for debut in range(0, len(figures), 4):
            lot = figures[debut : debut + 4]
            vecteurs = encoder_images([config.DATA / n.metadata["image"] for n in lot])
            noeuds_images = []
            for i, (figure, vecteur) in enumerate(zip(lot, vecteurs)):
                description = decrire_image(config.DATA / figure.metadata["image"])
                noeuds_images.append(
                    TextNode(
                        id_=f"{version}_figure_{debut + i}",
                        text=description,
                        embedding=vecteur,
                        metadata={
                            **figure.metadata,
                            "description": description,
                            "version": version,
                        },
                    )
                )
            images.ajouter(noeuds_images)
            print(f"Figures CLIP : {debut + len(lot)}/{len(figures)}", flush=True)
    except Exception as erreur:
        base.supprimer(version)
        images.supprimer(version)
        raise RuntimeError(
            "Indexation interrompue ; l'index précédent reste actif. Les descriptions déjà calculées sont conservées pour réessayer."
            f" Détail : {erreur}"
        ) from erreur
    # Un seul point publie la version commune aux deux espaces vectoriels.
    publier_index(version, compteurs)
    if ancienne_version:
        base.supprimer(ancienne_version)
        images.supprimer(ancienne_version)
    print(
        f"Qdrant : {compteurs['passages']} passages, {compteurs['tableaux']} tableaux et {compteurs['figures']} figures décrites indexés.",
        flush=True,
    )
    return compteurs


def cli():
    try:
        main()
    except (ValueError, RuntimeError) as erreur:
        raise SystemExit(str(erreur)) from erreur


if __name__ == "__main__":
    cli()
