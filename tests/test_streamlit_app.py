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
TEXTE_REPONSE = "Voir manuel.pdf, page 2."
SOURCES = "- manuel.pdf, page 2, figure : processed/figures/voyant.png"
REPONSE = f"{TEXTE_REPONSE}\n\nSources consultées :\n{SOURCES}"
LEGENDE = "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
PARCOURS = ["Orchestrateur", "Agent documentaire", "Orchestrateur", "END"]
HORS_LIGNE = (
    "API injoignable à http://127.0.0.1:8010. Démarrez-la avec : uv run maintidoc-api"
)
COMPTES = {
    "cle-tech": {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]},
    "cle-chef": {
        "identifiant": "chef.casa",
        "role": "chef_equipe",
        "sites": ["CASA"],
    },
}
TITRE = "Bourrage papier récurrent"
DESCRIPTION = "Bourrages répétés au bac arrière depuis la dernière intervention."
EMPREINTE = "e" * 64
BROUILLON = {
    "id": "b1",
    "equipement": "IMP-CASA-01",
    "titre": TITRE,
    "description": DESCRIPTION,
    "empreinte": EMPREINTE,
    "expire_le": "2026-12-19T10:15:00Z",
}
PARCOURS_MAINTENANCE = [
    "Orchestrateur",
    "Identification de l'équipement",
    "Consultation de la maintenance",
    "Analyse de la demande",
    "Attente d'approbation",
]
TICKET_CREE = "Ticket T-0004 créé pour IMP-CASA-01 : « Bourrage papier récurrent »."


def reponse_maintenance(statut, reponse, **champs):
    return {
        "conversation_id": "c1",
        "statut": statut,
        "reponse": reponse,
        "parcours": PARCOURS_MAINTENANCE,
        "sources": [],
        "figures": [],
        "brouillon": None,
        "ticket": None,
        "clarification": None,
        "erreur": None,
        **champs,
    }


def png():
    flux = BytesIO()
    Image.new("RGB", (160, 120), "blue").save(flux, format="PNG")
    return flux.getvalue()


@pytest.fixture
def interface(monkeypatch):
    simule = SimpleNamespace(
        questions=[],
        imports=[],
        indexations=[],
        manuels=[],
        listes=[],
        cles=[],
        photos=[],
        references=[],
        codes=[],
        approbations=[],
        consultations=[],
        reponse_approbation=None,
    )

    def moi(*, cle):
        if cle not in COMPTES:
            raise api_client.ErreurAPI("Clé d'accès invalide.")
        return COMPTES[cle]

    def poser_question(question, photo_reference="", *, cle):
        simule.questions.append(question)
        simule.cles.append(cle)
        simule.references.append(photo_reference)
        if question == "Brouillon":
            return reponse_maintenance(
                "approbation_requise",
                "Historique de IMP-CASA-01 consulté. Un brouillon est proposé.",
                brouillon=BROUILLON,
            )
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

    def importer_document(nom, contenu, *, cle):
        simule.imports.append((nom, contenu))
        return "manuel_abc.pdf"

    def code_liaison(*, cle):
        simule.codes.append(cle)
        return {"code": "ABCD2345", "expire_le": "2026-12-20T01:10:00Z"}

    def importer_photo(nom, contenu, *, cle):
        simule.photos.append((nom, contenu, cle))
        return "photo_abc.png"

    def indexer(*, cle):
        simule.indexations.append("indexation")
        return "Indexation terminée : 1 passage et 0 figure."

    def documents_indexes(*, cle):
        simule.listes.append(cle)
        return list(simule.manuels)

    def approuver(conversation_id, decision, empreinte, *, cle):
        simule.approbations.append((conversation_id, decision, empreinte, cle))
        if simule.reponse_approbation is not None:
            return simule.reponse_approbation
        if decision == "annuler":
            return reponse_maintenance(
                "terminee", "Brouillon annulé : aucun ticket créé."
            )
        ticket = {"id": "T-0004", "equipement": "IMP-CASA-01", "titre": TITRE}
        return reponse_maintenance("terminee", TICKET_CREE, ticket=ticket)

    def historique_equipement(equipement, *, cle):
        simule.consultations.append((equipement, cle))
        if equipement == "IMP-RABAT-01":
            raise api_client.ErreurAPI(
                "Accès refusé : IMP-RABAT-01 n'est pas rattaché à un site de votre compte."
            )
        return {
            "equipement": {
                "id": "IMP-CASA-01",
                "famille": "imprimante",
                "modele": "Epson ET-2850",
                "numero_serie": "X5NC001234",
                "site": "CASA",
                "mise_en_service": "2024-03-12",
            },
            "interventions": [
                {
                    "date": "2026-05-14",
                    "type": "corrective",
                    "resume": "Bourrage papier récurrent.",
                    "intervenant": "tech.casa",
                }
            ],
        }

    def tickets_ouverts(equipement, *, cle):
        return {
            "equipement": equipement,
            "tickets": [
                {
                    "id": "T-0009",
                    "equipement": equipement,
                    "titre": "Voyant encre",
                    "description": "Le voyant reste allumé.",
                    "statut": "ouvert",
                    "cree_par": "tech.casa",
                    "cree_le": "2026-12-01T09:00:00",
                }
            ],
        }

    monkeypatch.setattr(api_client, "historique_equipement", historique_equipement)
    monkeypatch.setattr(api_client, "tickets_ouverts", tickets_ouverts)
    monkeypatch.setattr(api_client, "moi", moi)
    monkeypatch.setattr(api_client, "poser_question", poser_question)
    monkeypatch.setattr(api_client, "importer_document", importer_document)
    monkeypatch.setattr(api_client, "importer_photo", importer_photo)
    monkeypatch.setattr(api_client, "code_liaison", code_liaison)
    monkeypatch.setattr(api_client, "indexer", indexer)
    monkeypatch.setattr(api_client, "documents_indexes", documents_indexes)
    monkeypatch.setattr(api_client, "approuver", approuver)
    return AppTest.from_file(str(APP), default_timeout=20).run(), simule


def connecter(app, cle="cle-tech"):
    app.text_input(key="saisie_cle").input(cle)
    app.button(key="connexion").click().run()
    return app


def cles_boutons(app):
    return [bouton.key for bouton in app.button]


def pdf_de_test():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Manuel de test")
        return pdf.tobytes()


def test_question_texte_affiche_une_figure_du_manuel(interface):
    app, simule = interface
    connecter(app, "cle-chef")
    assert not app.exception
    assert simule.cles == [] and simule.listes == ["cle-chef"]
    assert not simule.questions  # Ouvrir l'interface n'appelle aucun modèle.
    assert app.sidebar.selectbox[0].label == "PDF indexés"
    assert app.sidebar.selectbox[0].proto.disabled
    assert list(app.file_uploader(key="manuel_pdf").proto.type) == [".pdf"]
    app.chat_input[0].set_value("Que signifie E02 ?").run()
    assert not app.exception
    assert simule.questions == ["Que signifie E02 ?"]
    assert simule.cles == ["cle-chef"]
    assert not app.chat_message[0].image
    reponse = app.chat_message[-1]
    assert reponse.markdown[0].value == TEXTE_REPONSE
    sources = reponse.expander[0]
    assert sources.label == "Sources consultées"
    assert not sources.proto.expanded
    assert sources.markdown[0].value == SOURCES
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
    connecter(app)
    app.chat_input[0].set_value("Échec").run()
    assert not app.exception
    assert "Ollama" in app.error[0].value
    assert app.code[0].value == "Serveur indisponible"
    app.chat_input[0].set_value("Réessayer").run()
    assert not app.exception
    assert len(simule.questions) == 2
    assert app.chat_message[-1].markdown[0].value == TEXTE_REPONSE


def test_api_injoignable_affichee_sans_exception(interface):
    app, _ = interface
    connecter(app)
    app.chat_input[0].set_value("Hors ligne").run()
    assert not app.exception
    assert "l'API" in app.error[0].value
    assert "uv run maintidoc-api" in app.code[0].value


def test_import_pdf_indexation_et_erreur_recuperable(interface, monkeypatch):
    app, simule = interface
    connecter(app, "cle-chef")
    contenu = pdf_de_test()
    app.file_uploader(key="manuel_pdf").upload(
        "manuel.pdf", contenu, "application/pdf"
    ).run()
    assert not simule.imports and not simule.indexations

    def echec(*, cle):
        raise api_client.ErreurAPI("Ollama indisponible")

    monkeypatch.setattr(api_client, "indexer", echec)
    app.button(key="indexer").click().run()
    assert not app.exception
    assert simule.imports == [("manuel.pdf", contenu)]
    assert "Ollama indisponible" in app.error[0].value
    assert app.session_state["import_pdf"] == "manuel_abc.pdf"

    def indexer(*, cle):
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
    connecter(app, "cle-chef")

    def refuser(nom, contenu, *, cle):
        raise api_client.ErreurAPI("Fichier invalide : PDF protégé ou sans page.")

    monkeypatch.setattr(api_client, "importer_document", refuser)
    app.file_uploader(key="manuel_pdf").upload(
        "invalide.pdf", b"invalide", "application/pdf"
    ).run()
    app.button(key="indexer").click().run()
    assert not app.exception
    assert "Fichier invalide" in app.error[0].value
    assert not simule.indexations


def test_liste_indisponible_ne_bloque_pas_streamlit(interface, monkeypatch):
    app, _ = interface
    connecter(app)

    def indisponible(*, cle):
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
    connecter(app, "cle-chef")

    def echec(*, cle):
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
    connecter(app)
    assert config.LONGUEUR_MAX_QUESTION == 2000
    assert app.chat_input[0].proto.max_chars == config.LONGUEUR_MAX_QUESTION


def test_sans_connexion_aucune_question(interface):
    app, simule = interface
    assert not app.exception
    assert app.chat_input[0].proto.disabled
    assert any("maintidoc-comptes init" in info.value for info in app.info)
    assert not app.file_uploader and not app.sidebar.selectbox
    assert "connexion" in cles_boutons(app) and "indexer" not in cles_boutons(app)
    assert simule.questions == [] and simule.listes == []


def test_mauvaise_cle_affiche_l_erreur(interface):
    app, simule = interface
    connecter(app, "mauvaise")
    assert not app.exception
    assert "Clé d'accès invalide." in [erreur.value for erreur in app.error]
    assert app.chat_input[0].proto.disabled
    assert "connexion" in cles_boutons(app)
    assert simule.listes == []


def test_technicien_ne_voit_pas_l_import(interface):
    app, _ = interface
    connecter(app, "cle-tech")
    assert not app.exception
    assert [envoi.key for envoi in app.file_uploader] == ["photo_question"]
    assert "indexer" not in cles_boutons(app)
    assert app.sidebar.selectbox[0].label == "PDF indexés"
    assert "Connecté : tech.casa (technicien, CASA)" in [
        caption.value for caption in app.sidebar.caption
    ]
    assert not app.chat_input[0].proto.disabled


def test_brouillon_approuve(interface):
    app, simule = interface
    connecter(app)
    app.chat_input[0].set_value("Brouillon").run()
    assert not app.exception
    assert {"approuver_c1", "annuler_c1"} <= set(cles_boutons(app))
    assert "Brouillon de ticket — IMP-CASA-01" in [
        titre.value for titre in app.subheader
    ]
    # Le contenu approuvé s'affiche tel quel, sans interprétation Markdown.
    assert [TITRE, DESCRIPTION] == [texte.value for texte in app.text]
    assert any(caption.value.startswith("Expire à ") for caption in app.caption)
    app.button(key="approuver_c1").click().run()
    assert not app.exception
    assert simule.approbations == [("c1", "approuver", EMPREINTE, "cle-tech")]
    assert "approuver_c1" not in cles_boutons(app)
    assert app.chat_message[-1].markdown[0].value == TICKET_CREE
    assert app.session_state.messages[1]["decision"] == "approuver"


def test_echec_de_creation_garde_les_boutons(interface):
    app, simule = interface
    simule.reponse_approbation = reponse_maintenance(
        "approbation_requise",
        "Historique de IMP-CASA-01 consulté. Un brouillon est proposé.",
        brouillon=BROUILLON,
        erreur="Serveur de maintenance injoignable.",
    )
    connecter(app)
    app.chat_input[0].set_value("Brouillon").run()
    app.button(key="approuver_c1").click().run()
    assert not app.exception
    assert "Serveur de maintenance injoignable." in [e.value for e in app.error]
    assert {"approuver_c1", "annuler_c1"} <= set(cles_boutons(app))
    assert len(app.chat_message) == 2


def test_erreur_api_sur_approbation_garde_les_boutons(interface, monkeypatch):
    app, _ = interface

    def refuser(conversation_id, decision, empreinte, *, cle):
        raise api_client.ErreurAPI(
            "Brouillon expiré (15 minutes) : reposez la question."
        )

    connecter(app)
    app.chat_input[0].set_value("Brouillon").run()
    monkeypatch.setattr(api_client, "approuver", refuser)
    app.button(key="approuver_c1").click().run()
    assert not app.exception
    assert any("Brouillon expiré" in erreur.value for erreur in app.error)
    assert "approuver_c1" in cles_boutons(app)


def test_annulation(interface):
    app, simule = interface
    connecter(app)
    app.chat_input[0].set_value("Brouillon").run()
    app.button(key="annuler_c1").click().run()
    assert not app.exception
    assert simule.approbations == [("c1", "annuler", EMPREINTE, "cle-tech")]
    assert "approuver_c1" not in cles_boutons(app)
    assert "annuler_c1" not in cles_boutons(app)
    assert app.chat_message[-1].markdown[0].value == (
        "Brouillon annulé : aucun ticket créé."
    )


def test_deconnexion_efface_l_historique(interface):
    app, _ = interface
    connecter(app)
    app.chat_input[0].set_value("Que signifie E02 ?").run()
    assert app.chat_message
    app.button(key="deconnexion").click().run()
    assert not app.exception
    assert not app.chat_message
    assert app.session_state.messages == []
    assert app.chat_input[0].proto.disabled
    assert "connexion" in cles_boutons(app)


def test_carte_maintenance_sur_l_accueil(interface):
    app, _ = interface
    connecter(app)
    assert [titre.value for titre in app.subheader] == [
        "Dépannage",
        "Garantie",
        "Maintenance",
    ]
    assert any("IMP-CASA-01" in caption.value for caption in app.caption)


def test_consultation_d_un_equipement(interface):
    app, simule = interface
    connecter(app)
    app.text_input(key="equipement_saisi").input(" imp-casa-01 ")
    app.button(key="consulter_equipement").click().run()
    assert not app.exception
    assert simule.consultations == [("IMP-CASA-01", "cle-tech")]
    assert "IMP-CASA-01 — Epson ET-2850, site CASA" in [s.value for s in app.subheader]
    historique, tickets = app.table
    assert "Bourrage papier récurrent." in historique.value.to_string()
    assert "Voyant encre" in tickets.value.to_string()
    # Aucune question n'a été posée au modèle pour consulter la fiche.
    assert simule.questions == []


def test_consultation_refusee_affiche_l_erreur(interface):
    app, _ = interface
    connecter(app)
    app.text_input(key="equipement_saisi").input("IMP-RABAT-01")
    app.button(key="consulter_equipement").click().run()
    assert not app.exception
    assert any("Accès refusé" in erreur.value for erreur in app.error)
    assert not app.table


def test_photo_jointe_importee_une_fois_et_envoyee_avec_les_questions(interface):
    app, simule = interface
    connecter(app, "cle-tech")
    envoi = app.file_uploader(key="photo_question")
    assert list(envoi.proto.type) == [".png", ".jpg", ".jpeg", ".webp"]
    image = png()
    envoi.upload("voyant.png", image, "image/png").run()
    assert not app.exception
    assert simule.photos == []  # La photo ne part qu'avec une question.
    app.chat_input[0].set_value("Que signifie ce voyant ?").run()
    assert not app.exception
    assert simule.photos == [("voyant.png", image, "cle-tech")]
    assert simule.references == ["photo_abc.png"]
    assert "Photo jointe : voyant.png" in [
        legende.value for legende in app.chat_message[0].caption
    ]
    app.chat_input[0].set_value("Et ensuite ?").run()
    assert len(simule.photos) == 1  # Même photo : la référence est réutilisée.
    assert simule.references == ["photo_abc.png", "photo_abc.png"]


def test_sans_photo_la_question_part_sans_reference(interface):
    app, simule = interface
    connecter(app)
    app.chat_input[0].set_value("Que signifie E02 ?").run()
    assert not app.exception
    assert simule.photos == [] and simule.references == [""]


def test_photo_refusee_affiche_l_erreur(interface, monkeypatch):
    app, simule = interface
    connecter(app)

    def refuser(nom, contenu, *, cle):
        raise api_client.ErreurAPI("Formats acceptés : PNG, JPEG et WebP.")

    monkeypatch.setattr(api_client, "importer_photo", refuser)
    app.file_uploader(key="photo_question").upload("voyant.png", png(), "image/png")
    app.chat_input[0].set_value("Que signifie ce voyant ?").run()
    assert not app.exception
    assert "Formats acceptés" in app.code[0].value
    assert simule.questions == []


def test_code_de_liaison_telegram_affiche_a_la_demande(interface):
    app, simule = interface
    connecter(app, "cle-tech")
    assert simule.codes == []  # aucun code sans demande explicite
    app.button(key="lier_messagerie").click().run()
    assert not app.exception
    assert simule.codes == ["cle-tech"]
    assert app.sidebar.code[0].value == "/start ABCD2345"
    assert any(
        "Expire à" in legende.value and "usage unique" in legende.value
        for legende in app.sidebar.caption
    )
