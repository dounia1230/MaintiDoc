"""Vérifier l'interface sans Ollama ni serveur MCP."""

from pathlib import Path

import httpx
import pytest
from PIL import Image
from qdrant_client.http.exceptions import ResponseHandlingException
from streamlit.testing.v1 import AppTest

from maintidoc import config
from maintidoc.agents import graph
from maintidoc.mcp import client
from maintidoc.retrieval import vector_store

APP = Path(__file__).resolve().parents[1] / "clients" / "streamlit_app.py"
REPONSE = (
    "Voir manuel.pdf, page 2.\n\nSources consultées :\n"
    "- manuel.pdf, page 2, figure : processed/figures/voyant.png"
)


@pytest.fixture
def interface(monkeypatch, tmp_path):
    figures = tmp_path / "processed" / "figures"
    figures.mkdir(parents=True)
    Image.new("RGB", (160, 120), "blue").save(figures / "voyant.png")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(vector_store, "manuels_indexes", lambda: [])
    appels = []

    class GrapheSimule:
        async def astream(self, etat, stream_mode):
            appels.append(etat)
            assert stream_mode == "updates"
            yield {"orchestrateur": {"destination": "documentation"}}
            if etat["question"] == "Échec":
                raise ConnectionError("Serveur indisponible")
            reponse = (
                "Aucune information disponible."
                if etat["question"] == "Autre question"
                else REPONSE
            )
            yield {"agent_documentaire": {"reponse": reponse}}
            yield {"orchestrateur": {"destination": "fin"}}

    monkeypatch.setattr(graph, "construire_graphe", GrapheSimule)
    return AppTest.from_file(str(APP), default_timeout=20).run(), appels


def test_question_texte_affiche_une_figure_du_manuel(interface):
    app, appels = interface
    assert not app.exception
    assert not appels  # Ouvrir l'interface n'appelle aucun modèle.
    assert app.sidebar.selectbox[0].label == "PDF indexés"
    assert app.sidebar.selectbox[0].proto.disabled
    assert list(app.file_uploader[0].proto.type) == [".pdf"]
    app.chat_input[0].set_value("Que signifie E02 ?").run()
    assert not app.exception
    assert appels == [{"question": "Que signifie E02 ?"}]
    assert not app.chat_message[0].image
    assert app.chat_message[-1].markdown[0].value == REPONSE
    assert app.session_state.messages[-1]["figures"][0]["legende"] == (
        "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
    )
    assert len(app.chat_message[-1].image) == 1
    assert app.chat_message[-1].caption[0].value == (
        "Orchestrateur → Agent documentaire → Orchestrateur → END"
    )
    app.chat_input[0].set_value("Autre question").run()
    assert not app.exception
    assert appels[-1] == {"question": "Autre question"}
    assert len(app.chat_message) == 4
    assert not app.chat_message[-1].image
    assert len(app.chat_message[1].image) == 1
    app.button(key="effacer").click().run()
    assert not app.chat_message
    assert len(appels) == 2


def test_erreur_visible_et_nouvelle_question_possible(interface):
    app, appels = interface
    app.chat_input[0].set_value("Échec").run()
    assert not app.exception
    assert "Ollama" in app.error[0].value
    assert app.code[0].value == "Serveur indisponible"
    app.chat_input[0].set_value("Réessayer").run()
    assert not app.exception
    assert len(appels) == 2
    assert app.chat_message[-1].markdown[0].value == REPONSE


def test_import_pdf_indexation_et_erreur_recuperable(interface, monkeypatch):
    import pymupdf

    app, appels = interface
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Manuel de test")
        contenu = pdf.tobytes()
    app.file_uploader[0].upload("manuel.pdf", contenu, "application/pdf").run()
    assert not list(config.dossier("documents").glob("*.pdf"))
    assert not appels

    async def echec():
        [manuel] = config.dossier("documents").glob("*.pdf")
        assert manuel.read_bytes() == contenu
        raise RuntimeError("Ollama indisponible")

    monkeypatch.setattr(client, "indexer_manuels", echec)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Ollama indisponible" in app.error[0].value
    assert app.session_state["import_pdf"]

    async def indexer():
        manuels.append(next(config.dossier("documents").glob("*.pdf")).name)
        return "Indexation terminée : 1 passage et 0 figure."

    manuels = []
    monkeypatch.setattr(vector_store, "manuels_indexes", lambda: manuels)
    monkeypatch.setattr(client, "indexer_manuels", indexer)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Indexation terminée" in app.success[0].value
    assert "import_pdf" not in app.session_state
    assert app.sidebar.selectbox[0].options == manuels
    assert not app.sidebar.selectbox[0].proto.disabled


def test_pdf_invalide_empeche_indexation(interface, monkeypatch):
    app, _ = interface
    appels = []

    async def indexer():
        appels.append("indexation")

    monkeypatch.setattr(client, "indexer_manuels", indexer)
    app.file_uploader[0].upload("invalide.pdf", b"invalide", "application/pdf").run()
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Fichier invalide" in app.error[0].value
    assert not appels


def test_liste_indisponible_ne_bloque_pas_streamlit(interface, monkeypatch):
    app, _ = interface

    def qdrant_indisponible():
        raise ResponseHandlingException(ConnectionError("Qdrant indisponible"))

    monkeypatch.setattr(vector_store, "manuels_indexes", qdrant_indisponible)
    app.run()
    assert not app.exception
    assert app.chat_input
    assert "Liste des PDF indexés indisponible." in [
        caption.value for caption in app.sidebar.caption
    ]


def test_indexation_affiche_la_cause_du_groupe_erreurs(interface, monkeypatch):
    app, _ = interface

    async def indexer():
        raise ExceptionGroup("TaskGroup", [httpx.ConnectError("")])

    monkeypatch.setattr(client, "indexer_manuels", indexer)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Serveur MCP injoignable" in app.error[0].value
    assert "TaskGroup" not in app.error[0].value
