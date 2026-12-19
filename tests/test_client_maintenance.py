"""Client MCP de maintenance contre le vrai serveur, lancé dans un fil local."""

import asyncio
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from aides_mcp import serveur_maintenance
from maintidoc import config
from maintidoc.mcp import client
from maintidoc.security import comptes
from maintidoc.security.jetons import empreinte_brouillon, jeton_approbation

GRAINE = Path(__file__).resolve().parents[1] / "data" / "maintenance" / "parc_demo.json"


@pytest.fixture
def serveur_local(tmp_path, monkeypatch, secret):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "maintenance").mkdir()
    shutil.copy(GRAINE, tmp_path / "maintenance" / "parc_demo.json")
    comptes.creer_comptes_demo()
    with serveur_maintenance() as url:
        monkeypatch.setattr(client, "MAINTENANCE_MCP_URL", url)
        yield url


def test_lecture_par_http_avec_identite(serveur_local):
    historique = asyncio.run(client.historique("tech.casa", "IMP-CASA-01"))
    assert historique["equipement"]["id"] == "IMP-CASA-01"
    assert len(historique["interventions"]) == 6
    tickets = asyncio.run(client.tickets_ouverts("tech.casa", "IMP-CASA-02"))
    assert [t["id"] for t in tickets["tickets"]] == ["T-0001"]


def test_refus_sans_prefixe_technique(serveur_local):
    with pytest.raises(RuntimeError) as erreur:
        asyncio.run(client.tickets_ouverts("tech.casa", "IMP-RABAT-01"))
    assert str(erreur.value).startswith("Accès refusé")
    assert "Error executing tool" not in str(erreur.value)


def test_creation_idempotente_par_http(serveur_local):
    empreinte = empreinte_brouillon("IMP-CASA-01", "Titre", "Description longue")
    jeton = jeton_approbation("b9", "tech.casa", "IMP-CASA-01", empreinte)
    a = asyncio.run(
        client.creer_ticket(
            "tech.casa", "IMP-CASA-01", "Titre", "Description longue", jeton
        )
    )
    b = asyncio.run(
        client.creer_ticket(
            "tech.casa", "IMP-CASA-01", "Titre", "Description longue", jeton
        )
    )
    assert a["id"] == b["id"] == "T-0004"
    assert (a["deja_cree"], b["deja_cree"]) == (False, True)


def test_serveur_injoignable(monkeypatch, secret):
    monkeypatch.setattr(client, "MAINTENANCE_MCP_URL", "http://127.0.0.1:9/mcp")
    with pytest.raises(RuntimeError, match="uv run maintidoc-maintenance"):
        asyncio.run(client.historique("tech.casa", "IMP-CASA-01"))


def test_secret_absent_cote_client(monkeypatch):
    monkeypatch.delenv("MAINTIDOC_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="MAINTIDOC_SECRET"):
        asyncio.run(client.historique("tech.casa", "IMP-CASA-01"))


def test_reponse_illisible_du_serveur(monkeypatch, secret):
    class Session:
        async def call_tool(self, outil, arguments):
            bloc = SimpleNamespace(type="text", text="pas du JSON")
            return SimpleNamespace(
                content=[bloc], isError=False, structuredContent=None
            )

    class ClientSimule:
        def __init__(self, configuration):
            pass

        @asynccontextmanager
        async def session(self, nom):
            yield Session()

    monkeypatch.setattr(client, "MultiServerMCPClient", ClientSimule)
    with pytest.raises(
        RuntimeError, match="Réponse illisible du serveur de maintenance"
    ):
        asyncio.run(client.historique("tech.casa", "IMP-CASA-01"))
