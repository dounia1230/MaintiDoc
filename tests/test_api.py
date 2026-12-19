"""API FastAPI sans Ollama, MCP ni serveur Qdrant : le graphe est simulé."""

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc import config
from maintidoc.api import main as api_main
from maintidoc.security.identite import utilisateur_courant

REPONSE = (
    "Voir manuel.pdf, page 2.\n\nSources consultées :\n"
    "- manuel.pdf, page 2, figure : processed/figures/voyant.png"
)
PARCOURS = ["Orchestrateur", "Agent documentaire", "Orchestrateur", "END"]


def png_valide(taille=(160, 120)):
    flux = BytesIO()
    Image.new("RGB", taille, "blue").save(flux, format="PNG")
    return flux.getvalue()


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    figures = config.dossier("figures")
    figures.mkdir(parents=True)
    (figures / "voyant.png").write_bytes(png_valide())
    appels = []

    async def interroger(question, photo_reference=""):
        appels.append((question, photo_reference))
        if question == "Échec":
            raise ConnectionError("Serveur indisponible")
        return {"reponse": REPONSE, "parcours": PARCOURS}

    monkeypatch.setattr(api_main, "interroger", interroger)
    yield SimpleNamespace(client=TestClient(api_main.app), appels=appels)
    api_main.app.dependency_overrides.clear()


def test_question_renvoie_reponse_parcours_sources_figures(api):
    reponse = api.client.post("/questions", json={"question": "Que signifie E02 ?"})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["reponse"] == REPONSE
    assert corps["parcours"] == PARCOURS
    assert corps["sources"] == [
        {"source": "manuel.pdf", "page": 2, "figure": "processed/figures/voyant.png"}
    ]
    assert corps["figures"][0]["legende"] == (
        "manuel.pdf, page 2 — figure : processed/figures/voyant.png"
    )
    contenu = base64.b64decode(corps["figures"][0]["contenu_base64"])
    assert contenu.startswith(b"\x89PNG")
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


@pytest.mark.parametrize("methode,route", [("get", "/health"), ("post", "/questions")])
def test_chaque_route_identifie_l_utilisateur(api, methode, route):
    def refuser():
        raise HTTPException(status_code=401, detail="Identité requise")

    api_main.app.dependency_overrides[utilisateur_courant] = refuser
    options = {"json": {"question": "x"}} if methode == "post" else {}
    assert getattr(api.client, methode)(route, **options).status_code == 401
    assert api.appels == []
