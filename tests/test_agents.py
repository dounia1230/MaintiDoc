import asyncio
from types import SimpleNamespace

import pytest

from maintidoc.agents import nodes
from maintidoc.mcp import client


@pytest.mark.parametrize("photo", ["", "img_px200_01"])
def test_photo_transmise_sans_etre_inventee(monkeypatch, photo):
    arguments = []

    class OutilDistant:
        name = "rag_multimodal"

        async def ainvoke(self, params):
            arguments.append(params)
            return "Réponse sourcée"

    class ClientSimule:
        def __init__(self, configuration):
            pass

        async def get_tools(self):
            return [OutilDistant()]

    monkeypatch.setattr(client, "MultiServerMCPClient", ClientSimule)
    monkeypatch.setattr(nodes, "modele", lambda: None)
    monkeypatch.setattr(
        nodes, "create_agent", lambda **params: SimpleNamespace(**params)
    )

    async def executer():
        agent = await nodes.creer_agent_documentaire(photo)
        assert set(agent.tools[0].args) == {"question"}
        return await agent.tools[0].ainvoke({"question": "Que signifie E02 ?"})

    assert asyncio.run(executer()) == "Réponse sourcée"
    assert arguments == [{"question": "Que signifie E02 ?", "photo_reference": photo}]
