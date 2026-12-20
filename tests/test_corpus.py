"""Corpus : fiches internes fictives et téléchargement des documents du manifeste."""

from pathlib import Path

import httpx
import pymupdf
import pytest

from maintidoc import config
from maintidoc.ingestion import corpus, manifeste

FICHES = Path(__file__).resolve().parents[1] / "data" / "fiches_internes"
MENTION = "Document fictif – projet pédagogique"


def ligne(doc_id, url="", droits="technicien", **champs):
    return {
        **{colonne: "" for colonne in manifeste.COLONNES},
        "doc_id": doc_id,
        "titre": f"Titre {doc_id}",
        "famille": "pompe",
        "langue": "fr",
        "droits_acces": droits,
        "url_source": url,
        **champs,
    }


@pytest.fixture
def donnees(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "documents").mkdir()
    return tmp_path


def pdf_valide(texte="Notice de service"):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), texte)
        return pdf.tobytes()


def test_fiches_marquees_fictives_et_ajoutees_au_manifeste(donnees):
    corpus.ecrire_manifeste([ligne("ksb-etanorm-rx", "https://exemple.org/k.pdf")])
    chemins = corpus.generer_fiches(FICHES, date="2026-12-20")
    assert len(chemins) == 6
    for chemin in chemins:
        with pymupdf.open(chemin) as pdf:
            assert all(MENTION in page.get_text() for page in pdf)
    lignes = manifeste.lire_manifeste()
    assert list(lignes)[0] == "ksb-etanorm-rx"
    fiches = [lignes[c.stem] for c in chemins]
    assert {f["droits_acces"] for f in fiches} == {"technicien", "chef_equipe"}
    assert all(f["licence"] == MENTION and f["langue"] == "fr" for f in fiches)
    assert all(f["date_telechargement"] == "2026-12-20" for f in fiches)
    # Relancer remplace les lignes au lieu de les dupliquer.
    corpus.generer_fiches(FICHES, date="2026-12-21")
    assert len(manifeste.lire_manifeste()) == 7


def test_telechargement_garde_les_pdf_et_rejette_le_reste(donnees):
    pages = {
        "https://exemple.org/notice.pdf": httpx.Response(200, content=pdf_valide()),
        "https://exemple.org/connexion.pdf": httpx.Response(
            200, text="<html>Connectez-vous</html>"
        ),
        "https://exemple.org/absent.pdf": httpx.Response(404),
    }
    demandes = []

    def repondre(requete):
        demandes.append(str(requete.url))
        return pages[str(requete.url)]

    corpus.ecrire_manifeste(
        [
            ligne("notice", "https://exemple.org/notice.pdf"),
            ligne("connexion", "https://exemple.org/connexion.pdf"),
            ligne("absent", "https://exemple.org/absent.pdf"),
            ligne("fiche", ""),
            ligne("local", "file:///C:/secret.pdf"),
        ]
    )
    client = httpx.Client(transport=httpx.MockTransport(repondre))
    bilan = corpus.telecharger_corpus(client)
    assert bilan["telecharges"] == ["notice"]
    assert set(bilan["erreurs"]) == {"connexion", "absent", "local"}
    assert "PDF" in bilan["erreurs"]["connexion"]
    assert bilan["ignores"] == ["fiche"]
    assert (donnees / "documents" / "notice.pdf").read_bytes().startswith(b"%PDF")
    assert not (donnees / "documents" / "connexion.pdf").exists()
    assert "file:///C:/secret.pdf" not in demandes
    # Un fichier déjà présent n'est pas retéléchargé.
    demandes.clear()
    assert corpus.telecharger_corpus(client)["presents"] == ["notice"]
    assert "https://exemple.org/notice.pdf" not in demandes


def test_script_telecharge_puis_genere_les_fiches(donnees, monkeypatch, capsys):
    import importlib.util

    chemin = Path(__file__).resolve().parents[1] / "scripts" / "telecharger_corpus.py"
    spec = importlib.util.spec_from_file_location("telecharger_corpus", chemin)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    appels = []

    def telecharger(forcer=False):
        appels.append(("telecharger", forcer))
        return {
            "telecharges": ["a"],
            "presents": ["b"],
            "ignores": [],
            "erreurs": {"c": "404"},
        }

    def generer(sources, date):
        appels.append(("fiches", sources.name))
        return [donnees / "documents" / "f.pdf"]

    monkeypatch.setattr(script, "telecharger_corpus", telecharger)
    monkeypatch.setattr(script, "generer_fiches", generer)
    assert script.main(["--forcer"]) == 1
    assert appels == [("telecharger", True), ("fiches", "fiches_internes")]
    sortie = capsys.readouterr().out
    assert "1 téléchargé" in sortie and "c : 404" in sortie and "1 fiche" in sortie
