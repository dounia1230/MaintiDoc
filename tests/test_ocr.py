"""OCR local des pages scannées (Tesseract fra+eng intégré à PyMuPDF)."""

import pymupdf
import pytest

from maintidoc import config
from maintidoc.ingestion import pdf_parser

TEXTE = (
    "Consignation de la pompe : couper l'alimentation électrique, "
    "verrouiller le sectionneur et vérifier l'absence de tension."
)


def pdf_scanne(dossier, texte=TEXTE):
    """PDF dont la page n'est qu'une image : aucune couche texte."""
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 300), texte, fontsize=14)
        image = page.get_pixmap(dpi=200).tobytes("png")
    chemin = dossier / "scan.pdf"
    with pymupdf.open() as scan:
        page = scan.new_page()
        page.insert_image(page.rect, stream=image)
        scan.save(chemin)
    return chemin


@pytest.fixture
def donnees(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    return tmp_path


def test_page_scannee_lue_par_ocr(donnees, monkeypatch):
    pages = []

    def ocr(page):
        pages.append(page.number)
        return "Couper l'alimentation avant toute intervention sur la pompe."

    monkeypatch.setattr(pdf_parser, "texte_ocr", ocr)
    noeuds = pdf_parser.extraire_pdf(pdf_scanne(donnees))
    textes = [n for n in noeuds if n.metadata["type"] == "texte"]
    assert pages == [0]
    assert len(textes) == 1 and textes[0].metadata["ocr"] is True
    assert "Couper l'alimentation" in textes[0].text


def test_page_avec_couche_texte_sans_ocr(donnees, monkeypatch):
    def ocr(page):
        raise AssertionError("OCR inutile : la page a une couche texte")

    monkeypatch.setattr(pdf_parser, "texte_ocr", ocr)
    chemin = donnees / "natif.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), TEXTE[:60])
        pdf.save(chemin)
    (texte,) = pdf_parser.extraire_pdf(chemin)
    assert "ocr" not in texte.metadata


def test_sans_donnees_de_langue_l_ocr_est_ignore(donnees, monkeypatch, capsys):
    monkeypatch.setenv("OCR_TESSDATA", str(donnees / "absent"))
    noeuds = pdf_parser.extraire_pdf(pdf_scanne(donnees))
    assert not [n for n in noeuds if n.metadata["type"] == "texte"]
    assert "OCR ignoré" in capsys.readouterr().out


@pytest.mark.skipif(
    not (config.dossier_tessdata() / "fra.traineddata").is_file(),
    reason="fra.traineddata absent : voir README, section OCR",
)
def test_vrai_ocr_francais(tmp_path):
    with pymupdf.open(pdf_scanne(tmp_path)) as document:
        texte = pdf_parser.texte_ocr(document[0])
    assert "Consignation de la pompe" in texte
    assert "électrique" in texte and "vérifier" in texte
