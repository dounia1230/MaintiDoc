"""Adresse d'écoute des serveurs MCP : locale par défaut, réseau Compose sur demande."""

from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP

from maintidoc.mcp import maintenance_serveur
from maintidoc.mcp import server as serveur_documentaire
from maintidoc.mcp.ecoute import parametres_ecoute

INITIALISATION = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}


def test_par_defaut_ecoute_locale_sur_le_port_de_l_url():
    assert serveur_documentaire.mcp.settings.host == "127.0.0.1"
    assert serveur_documentaire.mcp.settings.port == 24001
    assert maintenance_serveur.mcp.settings.host == "127.0.0.1"
    assert maintenance_serveur.mcp.settings.port == 24002
    securite = serveur_documentaire.mcp.settings.transport_security
    assert securite.enable_dns_rebinding_protection
    assert "127.0.0.1:*" in securite.allowed_hosts


def test_compose_ecoute_partout_et_accepte_le_nom_du_service():
    parametres = parametres_ecoute("http://mcp:24001/mcp", "0.0.0.0", 24001)
    assert parametres["host"] == "0.0.0.0" and parametres["port"] == 24001
    securite = parametres["transport_security"]
    assert securite.allowed_hosts == ["127.0.0.1:*", "localhost:*", "[::1]:*", "mcp:*"]
    assert "http://mcp:*" in securite.allowed_origins
    locale = parametres_ecoute("http://127.0.0.1/mcp", "127.0.0.1", 24002)
    assert locale["port"] == 24002
    assert locale["transport_security"].allowed_hosts == [
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
    ]


def test_nom_d_hote_inconnu_refuse_par_le_serveur():
    serveur = FastMCP(
        name="essai",
        stateless_http=True,
        json_response=True,
        **parametres_ecoute("http://mcp:24001/mcp", "0.0.0.0", 24001),
    )
    entetes = {"accept": "application/json, text/event-stream"}
    with TestClient(
        serveur.streamable_http_app(), base_url="http://mcp:24001"
    ) as client:
        accepte = client.post("/mcp", json=INITIALISATION, headers=entetes)
        refuse = client.post(
            "/mcp", json=INITIALISATION, headers={**entetes, "host": "piege.example"}
        )
    assert accepte.status_code == 200
    assert refuse.status_code == 421
