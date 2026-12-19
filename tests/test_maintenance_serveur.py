"""Serveur MCP de maintenance : outils publiés et identité signée exigée."""

import asyncio
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from maintidoc import config
from maintidoc.mcp import maintenance_serveur as serveur
from maintidoc.security import comptes
from maintidoc.security.jetons import (
    empreinte_brouillon,
    jeton_approbation,
    jeton_identite,
)

GRAINE = Path(__file__).resolve().parents[1] / "data" / "maintenance" / "parc_demo.json"


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "maintenance").mkdir()
    shutil.copy(GRAINE, tmp_path / "maintenance" / "parc_demo.json")
    comptes.creer_comptes_demo()
    return tmp_path


def ctx_brut(entete):
    entetes = {} if entete is None else {"authorization": entete}
    return SimpleNamespace(
        request_context=SimpleNamespace(request=SimpleNamespace(headers=entetes))
    )


def ctx(identifiant):
    return ctx_brut(f"Bearer {jeton_identite(identifiant)}")


def test_outils_publies_sans_le_contexte():
    outils = {o.name: o for o in asyncio.run(serveur.mcp.list_tools())}
    assert list(outils) == [
        "get_equipment_history",
        "get_open_tickets",
        "create_ticket",
    ]
    assert list(outils["create_ticket"].inputSchema["properties"]) == [
        "equipment_id",
        "title",
        "description",
        "approval_token",
    ]
    assert list(outils["get_equipment_history"].inputSchema["properties"]) == [
        "equipment_id"
    ]
    assert list(outils["get_open_tickets"].inputSchema["properties"]) == [
        "equipment_id"
    ]


def test_identite_signee_exigee(base, secret):
    historique = serveur.get_equipment_history("IMP-CASA-01", ctx("tech.casa"))
    assert historique["equipement"]["id"] == "IMP-CASA-01"
    for entete in (
        None,
        "Bearer abc.def",
        jeton_identite("tech.casa"),
        f"Bearer {jeton_identite('inconnu')}",
        f"Bearer {jeton_approbation('b', 'tech.casa', 'IMP-CASA-01', 'e')}",
    ):
        with pytest.raises(ToolError, match="Identité"):
            serveur.get_open_tickets("IMP-CASA-01", ctx_brut(entete))


def test_refus_metier_en_erreur_d_outil(base, secret):
    with pytest.raises(ToolError, match="^Accès refusé"):
        serveur.get_equipment_history("IMP-RABAT-01", ctx("tech.casa"))
    with pytest.raises(ToolError, match="^Équipement inconnu"):
        serveur.get_open_tickets("IMP-CASA-09", ctx("tech.casa"))


def test_secret_absent_message_lisible(base, monkeypatch):
    monkeypatch.delenv("MAINTIDOC_SECRET", raising=False)
    with pytest.raises(ToolError, match="MAINTIDOC_SECRET"):
        serveur.get_open_tickets("IMP-CASA-01", ctx_brut("Bearer x.y"))
    with pytest.raises(ToolError, match="MAINTIDOC_SECRET"):
        serveur.create_ticket("IMP-CASA-01", "T", "D", "x.y", ctx_brut("Bearer x.y"))


def test_creation_par_l_outil(base, secret):
    empreinte = empreinte_brouillon("IMP-CASA-01", "Titre", "Description")
    jeton = jeton_approbation("b1", "tech.casa", "IMP-CASA-01", empreinte)
    ticket = serveur.create_ticket(
        "IMP-CASA-01", "Titre", "Description", jeton, ctx("tech.casa")
    )
    assert ticket["id"] == "T-0004" and ticket["deja_cree"] is False


def test_droits_relus_dans_les_comptes(base, secret):
    # La charge d'identité ne porte que l'identifiant : rôle et sites viennent de
    # la base des comptes, relue à chaque appel.
    with closing(sqlite3.connect(comptes.chemin_comptes())) as conn, conn:
        conn.execute(
            "UPDATE utilisateurs SET sites = 'RABAT' WHERE identifiant = ?",
            ("tech.casa",),
        )
    empreinte = empreinte_brouillon("IMP-CASA-01", "Titre", "Description")
    jeton = jeton_approbation("b1", "tech.casa", "IMP-CASA-01", empreinte)
    with pytest.raises(ToolError, match="Accès refusé"):
        serveur.create_ticket(
            "IMP-CASA-01", "Titre", "Description", jeton, ctx("tech.casa")
        )


def test_main_initialise_puis_demarre(base, monkeypatch):
    demarrages = []
    monkeypatch.setattr(
        serveur.mcp, "run", lambda transport: demarrages.append(transport)
    )
    serveur.main(["--reinitialiser"])
    assert demarrages == ["streamable-http"]
    assert (base / "maintenance" / "maintenance.sqlite").is_file()
