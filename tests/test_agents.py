import asyncio
from types import SimpleNamespace

import pytest

from maintidoc.agents import nodes
from maintidoc.mcp import client
from maintidoc.security import jetons


@pytest.mark.parametrize("photo", ["", "img_px200_01"])
def test_photo_transmise_sans_etre_inventee(monkeypatch, secret, photo):
    arguments, configurations = [], []

    class OutilDistant:
        name = "rag_multimodal"

        async def ainvoke(self, params):
            arguments.append(params)
            return "Réponse sourcée"

    class ClientSimule:
        def __init__(self, configuration):
            configurations.append(configuration)

        async def get_tools(self):
            return [OutilDistant()]

    monkeypatch.setattr(client, "MultiServerMCPClient", ClientSimule)
    monkeypatch.setattr(nodes, "modele", lambda: None)
    monkeypatch.setattr(
        nodes, "create_agent", lambda **params: SimpleNamespace(**params)
    )

    async def executer():
        agent = await nodes.creer_agent_documentaire(
            photo, "tech.casa", "What does error E02 mean?"
        )
        assert not agent.tools[0].args
        return await agent.tools[0].ainvoke({})

    assert asyncio.run(executer()) == "Réponse sourcée"
    assert arguments == [
        {"question": "What does error E02 mean?", "photo_reference": photo}
    ]
    # Le serveur documentaire relit les droits du compte signé, pas ceux du client.
    entete = configurations[0]["documentation"]["headers"]["Authorization"]
    charge = jetons.verifier(entete.removeprefix("Bearer "), "identite")
    assert charge["utilisateur"] == "tech.casa"


def test_agent_documentaire_exige_un_compte(monkeypatch):
    async def interdit(*args):
        raise AssertionError("serveur documentaire appelé sans compte")

    monkeypatch.setattr(nodes, "creer_agent_documentaire", interdit)
    resultat = asyncio.run(nodes.agent_documentaire({"question": "Q"}))
    assert "compte" in resultat["reponse"]
