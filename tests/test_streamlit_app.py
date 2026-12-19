"""Vérifier l'interface Streamlit sans API : le client HTTP est simulé."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from maintidoc.api import client as api_client

APP = Path(__file__).resolve().parents[1] / "clients" / "streamlit_app.py"
REPONSE = (
    "Voir manuel.pdf, page 2.\n\nSources consultées :\n"
    "- manuel.pdf, page 2, figure : processed/figures/voyant.png"
)
LEGENDE = "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
PARCOURS = ["Orchestrateur", "Agent documentaire", "Orchestrateur", "END"]
HORS_LIGNE = (
    "API injoignable à http://127.0.0.1:8010. Démarrez-la avec : uv run maintidoc-api"
)


def png():
    flux = BytesIO()
    Image.new("RGB", (160, 120), "blue").save(flux, format="PNG")
    return flux.getvalue()


@pytest.fixture
def interface(monkeypatch):
    simule = SimpleNamespace(questions=[], imports=[], indexations=[], manuels=[])

    def poser_question(question, photo_reference=""):
        simule.questions.append(question)
        if question == "Échec":
            raise api_client.ErreurAPI("Serveur indisponible")
        if question == "Hors ligne":
            raise api_client.ErreurAPI(HORS_LIGNE)
        if question == "Autre question":
            return {
                "reponse": "Aucune information disponible.",
                "parcours": PARCOURS,
                "sources": [],
                "figures": [],
            }
        return {
            "reponse": REPONSE,
            "parcours": PARCOURS,
            "sources": [{"source": "manuel.pdf", "page": 2, "figure": None}],
            "figures": [{"legende": LEGENDE, "contenu": png()}],
        }

    def importer_document(nom, contenu):
        simule.imports.append((nom, contenu))
        return "manuel_abc.pdf"

    def indexer():
        simule.indexations.append("indexation")
        return "Indexation terminée : 1 passage et 0 figure."

    monkeypatch.setattr(api_client, "poser_question", poser_question)
    monkeypatch.setattr(api_client, "importer_document", importer_document)
    monkeypatch.setattr(api_client, "indexer", indexer)
    monkeypatch.setattr(api_client, "documents_indexes", lambda: simule.manuels)
    return AppTest.from_file(str(APP), default_timeout=20).run(), simule


def pdf_de_test():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Manuel de test")
        return pdf.tobytes()


def test_question_texte_affiche_une_figure_du_manuel(interface):
    app, simule = interface
    assert not app.exception
    assert not simule.questions  # Ouvrir l'interface n'appelle aucun modèle.
    assert app.sidebar.selectbox[0].label == "PDF indexés"
    assert app.sidebar.selectbox[0].proto.disabled
    assert list(app.file_uploader[0].proto.type) == [".pdf"]
    app.chat_input[0].set_value("Que signifie E02 ?").run()
    assert not app.exception
    assert simule.questions == ["Que signifie E02 ?"]
    assert not app.chat_message[0].image
    assert app.chat_message[-1].markdown[0].value == REPONSE
    assert app.session_state.messages[-1]["figures"][0]["legende"] == LEGENDE
    assert len(app.chat_message[-1].image) == 1
    assert app.chat_message[-1].caption[0].value == (
        "Orchestrateur → Agent documentaire → Orchestrateur → END"
    )
    app.chat_input[0].set_value("Autre question").run()
    assert not app.exception
    assert simule.questions[-1] == "Autre question"
    assert len(app.chat_message) == 4
    assert not app.chat_message[-1].image
    assert len(app.chat_message[1].image) == 1
    app.button(key="effacer").click().run()
    assert not app.chat_message
    assert len(simule.questions) == 2


def test_erreur_visible_et_nouvelle_question_possible(interface):
    app, simule = interface
    app.chat_input[0].set_value("Échec").run()
    assert not app.exception
    assert "Ollama" in app.error[0].value
    assert app.code[0].value == "Serveur indisponible"
    app.chat_input[0].set_value("Réessayer").run()
    assert not app.exception
    assert len(simule.questions) == 2
    assert app.chat_message[-1].markdown[0].value == REPONSE


def test_api_injoignable_affichee_sans_exception(interface):
    app, _ = interface
    app.chat_input[0].set_value("Hors ligne").run()
    assert not app.exception
    assert "l'API" in app.error[0].value
    assert "uv run maintidoc-api" in app.code[0].value


def test_import_pdf_indexation_et_erreur_recuperable(interface, monkeypatch):
    app, simule = interface
    contenu = pdf_de_test()
    app.file_uploader[0].upload("manuel.pdf", contenu, "application/pdf").run()
    assert not simule.imports and not simule.indexations

    def echec():
        raise api_client.ErreurAPI("Ollama indisponible")

    monkeypatch.setattr(api_client, "indexer", echec)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert simule.imports == [("manuel.pdf", contenu)]
    assert "Ollama indisponible" in app.error[0].value
    assert app.session_state["import_pdf"] == "manuel_abc.pdf"

    def indexer():
        simule.manuels.append("manuel_abc.pdf")
        return "Indexation terminée : 1 passage et 0 figure."

    monkeypatch.setattr(api_client, "indexer", indexer)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Indexation terminée" in app.success[0].value
    assert "import_pdf" not in app.session_state
    assert app.sidebar.selectbox[0].options == ["manuel_abc.pdf"]
    assert not app.sidebar.selectbox[0].proto.disabled


def test_pdf_invalide_empeche_indexation(interface, monkeypatch):
    app, simule = interface

    def refuser(nom, contenu):
        raise api_client.ErreurAPI("Fichier invalide : PDF protégé ou sans page.")

    monkeypatch.setattr(api_client, "importer_document", refuser)
    app.file_uploader[0].upload("invalide.pdf", b"invalide", "application/pdf").run()
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Fichier invalide" in app.error[0].value
    assert not simule.indexations


def test_liste_indisponible_ne_bloque_pas_streamlit(interface, monkeypatch):
    app, _ = interface

    def indisponible():
        raise api_client.ErreurAPI("Qdrant indisponible : down")

    monkeypatch.setattr(api_client, "documents_indexes", indisponible)
    app.run()
    assert not app.exception
    assert app.chat_input
    assert "Liste des PDF indexés indisponible." in [
        caption.value for caption in app.sidebar.caption
    ]


def test_indexation_affiche_le_message_de_l_api(interface, monkeypatch):
    app, _ = interface

    def echec():
        raise api_client.ErreurAPI(
            "Serveur MCP injoignable à http://127.0.0.1:24001/mcp. "
            "Démarrez-le avec : uv run maintidoc-mcp"
        )

    monkeypatch.setattr(api_client, "indexer", echec)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Serveur MCP injoignable" in app.error[0].value


def test_saisie_limitee_a_la_longueur_acceptee_par_l_api(interface):
    from maintidoc import config

    app, _ = interface
    assert config.LONGUEUR_MAX_QUESTION == 2000
    assert app.chat_input[0].proto.max_chars == config.LONGUEUR_MAX_QUESTION
