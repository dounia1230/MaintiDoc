"""API FastAPI sans Ollama, MCP ni serveur Qdrant : le graphe est simulé."""

import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from qdrant_client.http.exceptions import ResponseHandlingException

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.api import main as api_main
from maintidoc.api import schemas
from maintidoc.ingestion import uploads
from maintidoc.security import comptes
from maintidoc.security.identite import Utilisateur, utilisateur_courant

REPONSE = (
    "Voir manuel.pdf, page 2.\n\nSources consultées :\n"
    "- manuel.pdf, page 2, figure : processed/figures/voyant.png"
)
PARCOURS = ["Orchestrateur", "Agent documentaire", "Orchestrateur", "END"]


def png_valide(taille=(160, 120)):
    flux = BytesIO()
    Image.new("RGB", taille, "blue").save(flux, format="PNG")
    return flux.getvalue()


def pdf_valide():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Manuel de test")
        return pdf.tobytes()


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    figures = config.dossier("figures")
    figures.mkdir(parents=True)
    (figures / "voyant.png").write_bytes(png_valide())
    appels = []

    async def interroger(question, photo_reference="", **options):
        appels.append((question, photo_reference))
        if question == "Échec":
            raise ConnectionError("Serveur indisponible")
        return {"conversation_id": "c1", "reponse": REPONSE, "parcours": PARCOURS}

    monkeypatch.setattr(api_main, "interroger", interroger)
    # Un chef d'équipe connecté (il peut importer et indexer) ; les tests de clés
    # passent par tests/test_comptes.py.
    api_main.app.dependency_overrides[utilisateur_courant] = lambda: Utilisateur(
        "chef.casa", "chef_equipe", ("CASA",)
    )
    client = TestClient(api_main.app, base_url=config.API_URL)
    yield SimpleNamespace(client=client, appels=appels)
    api_main.app.dependency_overrides.clear()


def test_question_renvoie_reponse_parcours_sources_figures(api):
    reponse = api.client.post("/questions", json={"question": "Que signifie E02 ?"})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["reponse"] == REPONSE
    assert corps["parcours"] == PARCOURS
    assert corps["incertitude"] is None and corps["clarification"] is None
    assert corps["sources"] == [
        {"source": "manuel.pdf", "page": 2, "figure": "processed/figures/voyant.png"}
    ]
    assert corps["figures"][0]["legende"] == (
        "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
    )
    contenu = base64.b64decode(corps["figures"][0]["contenu_base64"])
    assert contenu.startswith(b"\x89PNG")
    # La réponse cite la page 2 : la figure est une illustration citée.
    assert corps["figures"][0]["citee"] is True
    assert api.appels == [("Que signifie E02 ?", "")]


def test_question_vide_refusee(api):
    assert api.client.post("/questions", json={"question": "   "}).status_code == 422
    assert api.appels == []


def test_photo_absente_refusee_sans_appel_au_modele(api):
    reponse = api.client.post(
        "/questions", json={"question": "E02 ?", "photo_reference": "absente"}
    )
    assert reponse.status_code == 404
    assert "absente de data/images" in reponse.json()["detail"]
    assert api.appels == []


def test_echec_du_parcours_renvoie_503_avec_la_cause(api):
    reponse = api.client.post("/questions", json={"question": "Échec"})
    assert reponse.status_code == 503
    assert reponse.json()["detail"] == "Serveur indisponible"


def test_health_signale_chaque_service():
    qdrant = httpx.URL(config.QDRANT_URL)

    def repondre(requete):
        if (requete.url.host, requete.url.port) == (qdrant.host, qdrant.port):
            raise httpx.ConnectError("refusé", request=requete)
        return httpx.Response(404)

    async def verifier():
        transport = httpx.MockTransport(repondre)
        async with httpx.AsyncClient(transport=transport) as client:
            return await api_main.verifier_services(client)

    assert asyncio.run(verifier()) == {"ollama": True, "qdrant": False, "mcp": True}


@pytest.mark.parametrize(
    "services,statut",
    [
        ({"ollama": True, "qdrant": False, "mcp": True}, "degrade"),
        ({"ollama": True, "qdrant": True, "mcp": True}, "ok"),
    ],
)
def test_health_resume_l_etat_des_services(api, monkeypatch, services, statut):
    async def verifier_services(client):
        return services

    monkeypatch.setattr(api_main, "verifier_services", verifier_services)
    reponse = api.client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"statut": statut, "services": services}


@pytest.mark.parametrize(
    "methode,route",
    [
        ("get", "/health"),
        ("post", "/questions"),
        ("get", "/documents"),
        ("post", "/documents"),
        ("post", "/photos"),
        ("post", "/index"),
        ("get", "/moi"),
    ],
)
def test_chaque_route_identifie_l_utilisateur(api, methode, route):
    def refuser():
        raise HTTPException(status_code=401, detail="Identité requise")

    api_main.app.dependency_overrides[utilisateur_courant] = refuser
    options = {"json": {"question": "x"}} if methode == "post" else {}
    assert getattr(api.client, methode)(route, **options).status_code == 401
    assert api.appels == []


def test_import_pdf_puis_photo_utilisable_dans_une_question(api):
    document = api.client.post(
        "/documents", files={"fichier": ("manuel.pdf", pdf_valide(), "application/pdf")}
    )
    assert document.status_code == 201
    assert (config.dossier("documents") / document.json()["nom"]).is_file()
    photo = api.client.post(
        "/photos", files={"fichier": ("voyant.png", png_valide(), "image/png")}
    )
    assert photo.status_code == 201
    reference = photo.json()["reference"]
    assert (config.dossier("images") / reference).is_file()
    question = {"question": "E02 ?", "photo_reference": reference}
    assert api.client.post("/questions", json=question).status_code == 200
    assert api.appels[-1] == ("E02 ?", reference)


@pytest.mark.parametrize(
    "route,nom,contenu,message,limite",
    [
        ("/documents", "photo.png", png_valide(), "Formats acceptés : PDF.", None),
        (
            "/photos",
            "manuel.pdf",
            pdf_valide(),
            "Formats acceptés : PNG, JPEG et WebP.",
            None,
        ),
        ("/documents", "faux.pdf", b"invalide", "Fichier invalide", None),
        ("/photos", "faux.png", b"invalide", "Fichier invalide", None),
        ("/documents", "manuel.pdf", pdf_valide(), "50 Mo", 10),
    ],
)
def test_import_refuse_mauvais_type_ou_taille(
    api, monkeypatch, route, nom, contenu, message, limite
):
    if limite:
        monkeypatch.setattr(uploads, "TAILLE_MAX", limite)
    reponse = api.client.post(route, files={"fichier": (nom, contenu)})
    assert reponse.status_code == 422
    assert message in reponse.json()["detail"]
    assert not list(config.dossier("documents").glob("*"))
    assert not list(config.dossier("images").glob("*"))


def test_documents_indexes_et_qdrant_indisponible(api, monkeypatch):
    recus = []

    def indexes(droits):
        recus.append(droits)
        return ["A.pdf"]

    monkeypatch.setattr(api_main, "manuels_indexes", indexes)
    assert api.client.get("/documents").json() == {"documents": ["A.pdf"]}
    # La liste suit les droits du compte (ici chef.casa).
    assert recus == [["technicien", "chef_equipe"]]

    def indisponible(droits):
        raise ResponseHandlingException(ConnectionError("down"))

    monkeypatch.setattr(api_main, "manuels_indexes", indisponible)
    reponse = api.client.get("/documents")
    assert reponse.status_code == 503
    assert "Qdrant indisponible" in reponse.json()["detail"]


def test_index_lance_mcp_et_deplie_les_groupes_erreurs(api, monkeypatch):
    async def indexer(identifiant):
        assert identifiant == "chef.casa"
        return "Indexation terminée"

    monkeypatch.setattr(api_main, "indexer_manuels", indexer)
    reponse = api.client.post("/index")
    assert reponse.status_code == 200
    assert reponse.json() == {"message": "Indexation terminée"}

    async def echec(identifiant):
        raise ExceptionGroup("TaskGroup", [httpx.ConnectError("")])

    monkeypatch.setattr(api_main, "indexer_manuels", echec)
    reponse = api.client.post("/index")
    assert reponse.status_code == 502
    assert "Serveur MCP injoignable" in reponse.json()["detail"]
    assert "TaskGroup" not in reponse.json()["detail"]


def test_client_api_de_bout_en_bout(api, monkeypatch):
    monkeypatch.setattr(
        api_client,
        "_client",
        lambda timeout: TestClient(api_main.app, base_url=config.API_URL),
    )
    reponse = api_client.poser_question("Que signifie E02 ?", cle="cle-test")
    assert reponse["parcours"] == PARCOURS
    assert reponse["figures"][0]["legende"] == (
        "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
    )
    assert reponse["figures"][0]["contenu"].startswith(b"\x89PNG")
    nom = api_client.importer_document("manuel.pdf", pdf_valide(), cle="cle-test")
    assert (config.dossier("documents") / nom).is_file()
    reference = api_client.importer_photo("voyant.png", png_valide(), cle="cle-test")
    assert (config.dossier("images") / reference).read_bytes() == png_valide()
    with pytest.raises(api_client.ErreurAPI, match="PNG, JPEG et WebP"):
        api_client.importer_photo("voyant.gif", png_valide(), cle="cle-test")
    with pytest.raises(api_client.ErreurAPI, match="absente de data/images"):
        api_client.poser_question("E02 ?", "absente", cle="cle-test")
    with pytest.raises(api_client.ErreurAPI, match="at least 1 character"):
        api_client.poser_question("   ", cle="cle-test")


def client_simule(monkeypatch, repondre):
    requetes = []

    def traiter(requete):
        requetes.append(requete)
        return repondre(requete)

    monkeypatch.setattr(
        api_client,
        "_client",
        lambda timeout: httpx.Client(
            base_url="http://api.test", transport=httpx.MockTransport(traiter)
        ),
    )
    return requetes


def test_client_envoie_la_cle_du_compte(monkeypatch):
    compte = {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]}
    requetes = client_simule(monkeypatch, lambda r: httpx.Response(200, json=compte))
    assert api_client.moi(cle="cle-abc") == compte
    assert requetes[0].url.path == "/moi"
    assert requetes[0].headers["authorization"] == "Bearer cle-abc"


def test_client_approuve_et_decode_les_figures(monkeypatch):
    png = png_valide()
    corps = {
        "conversation_id": "c1",
        "statut": "terminee",
        "reponse": "Ticket T-0004 créé.",
        "figures": [
            {
                "legende": "figure",
                "contenu_base64": base64.b64encode(png).decode(),
                "citee": True,
            }
        ],
    }
    requetes = client_simule(monkeypatch, lambda r: httpx.Response(200, json=corps))
    resultat = api_client.approuver("c1", "approuver", "e" * 64, cle="cle-abc")
    assert resultat["figures"][0]["contenu"] == png
    assert resultat["figures"][0]["citee"] is True
    requete = requetes[0]
    assert requete.method == "POST"
    assert requete.url.path == "/conversations/c1/approbation"
    assert requete.headers["authorization"] == "Bearer cle-abc"
    assert json.loads(requete.content) == {
        "decision": "approuver",
        "empreinte": "e" * 64,
    }


def test_client_lit_historique_et_tickets(monkeypatch):
    corps = {"equipement": "P-101", "tickets": []}
    requetes = client_simule(monkeypatch, lambda r: httpx.Response(200, json=corps))
    assert api_client.tickets_ouverts("P-101", cle="cle-abc") == corps
    assert api_client.historique_equipement("P 101/x", cle="cle-abc") == corps
    assert [r.url.raw_path for r in requetes] == [
        b"/equipements/P-101/tickets",
        b"/equipements/P%20101%2Fx/historique",
    ]
    assert requetes[0].headers["authorization"] == "Bearer cle-abc"


@pytest.mark.parametrize("cle", ["clé-accentuée", "cle\nretour", ""])
def test_cle_mal_formee_refusee_sans_requete(monkeypatch, cle):
    requetes = client_simule(monkeypatch, lambda r: httpx.Response(200, json={}))
    with pytest.raises(api_client.ErreurAPI, match="Clé d'accès"):
        api_client.moi(cle=cle)
    assert requetes == []


@pytest.mark.parametrize(
    "exception,message",
    [
        (httpx.ConnectError, "uv run maintidoc-api"),
        (httpx.ReadTimeout, "Délai d'attente de l'API dépassé"),
    ],
)
def test_api_injoignable_donne_la_commande_de_demarrage(
    monkeypatch, exception, message
):
    def echouer(requete):
        raise exception("échec", request=requete)

    def client(timeout):
        transport = httpx.MockTransport(echouer)
        return httpx.Client(base_url="http://api.test", transport=transport)

    monkeypatch.setattr(api_client, "_client", client)
    with pytest.raises(api_client.ErreurAPI, match=message):
        api_client.documents_indexes(cle="cle-test")


@pytest.mark.parametrize(
    "erreur",
    [
        httpx.ReadTimeout("timed out"),
        ExceptionGroup("TaskGroup", [httpx.ReadTimeout("timed out")]),
    ],
)
def test_delai_depasse_sur_une_question_ne_parle_pas_d_indexation(
    api, monkeypatch, erreur
):
    async def interroger(question, photo_reference="", **options):
        raise erreur

    monkeypatch.setattr(api_main, "interroger", interroger)
    reponse = api.client.post("/questions", json={"question": "E02 ?"})
    assert reponse.status_code == 503
    assert "indexation" not in reponse.json()["detail"]
    assert "délai d'attente" in reponse.json()["detail"]
    assert "TaskGroup" not in reponse.json()["detail"]


@pytest.mark.parametrize(
    "entetes,statut",
    [
        ({"origin": "http://site-malveillant.example"}, 403),
        ({"host": "site-malveillant.example"}, 400),
    ],
)
def test_requete_d_un_autre_site_refusee_sans_rien_ecrire(
    api, monkeypatch, entetes, statut
):
    indexations = []

    async def indexer(identifiant):
        indexations.append("indexation")
        return "Indexation terminée"

    monkeypatch.setattr(api_main, "indexer_manuels", indexer)
    fichier = {"fichier": ("manuel.pdf", pdf_valide(), "application/pdf")}
    reponse = api.client.post("/documents", headers=entetes, files=fichier)
    assert reponse.status_code == statut
    assert not list(config.dossier("documents").glob("*"))
    assert api.client.post("/index", headers=entetes).status_code == statut
    assert not indexations


def test_page_docs_de_l_api_reste_utilisable(api):
    origine = config.API_URL.rstrip("/")
    reponse = api.client.post(
        "/questions", headers={"origin": origine}, json={"question": "E02 ?"}
    )
    assert reponse.status_code == 200


def test_reponse_api_reutilise_le_schema_documentaire(api):
    assert issubclass(schemas.Reponse, schemas.ReponseDocumentaire)
    assert set(schemas.ReponseDocumentaire.model_fields) == {
        "reponse",
        "sources",
        "incertitude",
        "clarification",
    }


def test_moi_avec_une_vraie_cle(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    cles = comptes.creer_comptes_demo()
    client = TestClient(api_main.app, base_url=config.API_URL)
    sans_cle = client.get("/moi")
    assert sans_cle.status_code == 401
    assert sans_cle.json()["detail"].startswith("Clé d'accès requise")
    reponse = client.get(
        "/moi", headers={"Authorization": f"Bearer {cles['tech.casa']}"}
    )
    assert reponse.status_code == 200
    assert reponse.json() == {
        "identifiant": "tech.casa",
        "role": "technicien",
        "sites": ["CASA"],
    }


def test_technicien_ne_modifie_pas_le_corpus(api, monkeypatch):
    indexations = []

    async def indexer(identifiant):
        indexations.append("indexation")
        return "Indexation terminée"

    monkeypatch.setattr(api_main, "indexer_manuels", indexer)
    api_main.app.dependency_overrides[utilisateur_courant] = lambda: Utilisateur(
        "tech.casa", "technicien", ("CASA",)
    )
    fichier = {"fichier": ("manuel.pdf", pdf_valide(), "application/pdf")}
    document = api.client.post("/documents", files=fichier)
    assert document.status_code == 403
    assert document.json()["detail"] == (
        "Action réservée aux chefs d'équipe et aux administrateurs."
    )
    assert not list(config.dossier("documents").glob("*"))
    assert api.client.post("/index").status_code == 403
    assert not indexations
    photo = {"fichier": ("photo.png", png_valide(), "image/png")}
    assert api.client.post("/photos", files=photo).status_code == 201


def test_question_renvoie_incertitude_et_clarification_de_la_documentation(
    api, monkeypatch
):
    texte = (
        "Je ne peux pas conclure.\n\nIncertitude : Aucun passage retrouvé.\n\n"
        "Clarification : Quel est le modèle exact ?"
    )

    async def interroger(question, photo_reference="", **options):
        return {"conversation_id": "c2", "reponse": texte, "parcours": PARCOURS}

    monkeypatch.setattr(api_main, "interroger", interroger)
    corps = api.client.post("/questions", json={"question": "Couple ?"}).json()
    assert corps["incertitude"] == "Aucun passage retrouvé."
    assert corps["clarification"] == "Quel est le modèle exact ?"
    assert corps["sources"] == []
