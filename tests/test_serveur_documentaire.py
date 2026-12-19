"""Serveur MCP documentaire : identité signée, droits relus dans les comptes."""

import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from maintidoc import config
from maintidoc.mcp import server as serveur
from maintidoc.mcp import tools
from maintidoc.security import comptes
from maintidoc.security.jetons import jeton_identite


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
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
    assert sorted(outils) == ["indexer_manuels", "rag_multimodal"]
    assert list(outils["rag_multimodal"].inputSchema["properties"]) == [
        "question",
        "photo_reference",
    ]
    assert outils["indexer_manuels"].inputSchema["properties"] == {}


@pytest.mark.parametrize(
    "identifiant, droits",
    [
        ("tech.casa", ["technicien"]),
        ("chef.casa", ["technicien", "chef_equipe"]),
        ("admin", ["technicien", "chef_equipe", "admin"]),
    ],
)
def test_recherche_limitee_aux_droits_du_compte(
    base, secret, monkeypatch, identifiant, droits
):
    recus = []

    async def rag(question, photo_reference="", *, droits):
        recus.append((question, photo_reference, droits))
        return "Réponse sourcée"

    monkeypatch.setattr(tools, "rag_multimodal", rag)
    resultat = asyncio.run(serveur.rag_multimodal("Q", ctx(identifiant), "photo"))
    assert resultat == "Réponse sourcée"
    assert recus == [("Q", "photo", droits)]


def test_identite_signee_exigee(base, secret, monkeypatch):
    async def rag(*args, **kwargs):
        raise AssertionError("recherche sans identité")

    monkeypatch.setattr(tools, "rag_multimodal", rag)
    for entete in (None, "Bearer abc.def", f"Bearer {jeton_identite('inconnu')}"):
        with pytest.raises(ToolError, match="Identité"):
            asyncio.run(serveur.rag_multimodal("Q", ctx_brut(entete)))


def test_indexation_reservee_aux_gestionnaires_du_corpus(base, secret, monkeypatch):
    appels = []

    async def indexer():
        appels.append("indexation")
        return "Indexation terminée"

    monkeypatch.setattr(tools, "indexer_manuels", indexer)
    with pytest.raises(ToolError, match="chefs d'équipe"):
        asyncio.run(serveur.indexer_manuels(ctx("tech.casa")))
    assert appels == []
    assert asyncio.run(serveur.indexer_manuels(ctx("chef.casa"))) == (
        "Indexation terminée"
    )
    with pytest.raises(ToolError, match="Identité"):
        asyncio.run(serveur.indexer_manuels(ctx_brut(None)))
