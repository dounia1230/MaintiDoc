"""Routes de lecture de la maintenance : historique et tickets ouverts d'un équipement."""

import pytest
from fastapi.testclient import TestClient

from maintidoc import config
from maintidoc.api import main as api_main
from maintidoc.security.identite import Utilisateur, utilisateur_courant

FICHE = {
    "id": "IMP-CASA-01",
    "famille": "imprimante",
    "modele": "Epson ET-2850",
    "numero_serie": "X5NC001234",
    "site": "CASA",
    "mise_en_service": "2024-03-12",
}
INTERVENTION = {
    "date": "2026-05-14",
    "type": "corrective",
    "resume": "Bourrage papier récurrent.",
    "intervenant": "tech.casa",
}
TICKET = {
    "id": "T-0001",
    "equipement": "IMP-CASA-02",
    "titre": "Bourrage papier récurrent",
    "description": "Bourrages répétés en recto verso.",
    "statut": "ouvert",
    "cree_par": "tech.casa",
    "cree_le": "2026-11-25T10:15:00",
}


@pytest.fixture
def api(monkeypatch):
    appels = []

    async def historique(identifiant, equipement):
        appels.append(("historique", identifiant, equipement))
        return {"equipement": FICHE, "interventions": [INTERVENTION]}

    async def tickets_ouverts(identifiant, equipement):
        appels.append(("tickets", identifiant, equipement))
        return {"equipement": "IMP-CASA-02", "tickets": [TICKET]}

    monkeypatch.setattr(api_main, "historique", historique)
    monkeypatch.setattr(api_main, "tickets_ouverts", tickets_ouverts)
    api_main.app.dependency_overrides[utilisateur_courant] = lambda: Utilisateur(
        "tech.casa", "technicien", ("CASA",)
    )
    yield TestClient(api_main.app, base_url=config.API_URL), appels
    api_main.app.dependency_overrides.clear()


def test_historique_d_un_equipement(api):
    client, appels = api
    r = client.get("/equipements/IMP-CASA-01/historique")
    assert r.status_code == 200
    assert r.json() == {"equipement": FICHE, "interventions": [INTERVENTION]}
    # L'identité transmise est celle du compte connecté, jamais un paramètre.
    assert appels == [("historique", "tech.casa", "IMP-CASA-01")]


def test_tickets_ouverts_d_un_equipement(api):
    client, appels = api
    r = client.get("/equipements/IMP-CASA-02/tickets")
    assert r.status_code == 200
    assert r.json() == {"equipement": "IMP-CASA-02", "tickets": [TICKET]}
    assert appels == [("tickets", "tech.casa", "IMP-CASA-02")]


@pytest.mark.parametrize(
    "message, code",
    [
        ("Équipement inconnu : IMP-CASA-09.", 404),
        (
            "Accès refusé : IMP-RABAT-01 n'est pas rattaché à un site de votre compte.",
            403,
        ),
        (
            "Serveur de maintenance injoignable à http://127.0.0.1:24002/mcp. "
            "Démarrez-le avec : uv run maintidoc-maintenance",
            503,
        ),
    ],
)
@pytest.mark.parametrize("route", ["historique", "tickets"])
def test_refus_et_pannes_du_service(api, monkeypatch, message, code, route):
    client, _ = api

    async def echec(identifiant, equipement):
        raise RuntimeError(message)

    monkeypatch.setattr(api_main, "historique", echec)
    monkeypatch.setattr(api_main, "tickets_ouverts", echec)
    r = client.get(f"/equipements/X/{route}")
    assert r.status_code == code
    assert r.json()["detail"] == message


def test_routes_de_maintenance_exigent_un_compte():
    client = TestClient(api_main.app, base_url=config.API_URL)
    assert client.get("/equipements/IMP-CASA-01/historique").status_code == 401
    assert client.get("/equipements/IMP-CASA-01/tickets").status_code == 401
