import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from maintidoc.agents import graph, nodes


@pytest.mark.parametrize("categorie", ["garantie", "documentation"])
def test_un_seul_specialiste_puis_retour(monkeypatch, categorie):
    appels = []

    class RouteurSimule:
        def with_structured_output(self, *args, **kwargs):
            return self

        async def ainvoke(self, messages):
            appels.append("routage")
            return SimpleNamespace(categorie=categorie)

    class AgentSimule:
        async def ainvoke(self, etat, **kwargs):
            appels.append(etat["messages"][0][1])
            return {"messages": [AIMessage(content="Réponse du spécialiste")]}

    async def documentaire(photo_reference, identifiant, question_originale):
        assert (photo_reference, identifiant) == ("photo_test", "tech.casa")
        assert question_originale == "Question complète"
        return AgentSimule()

    monkeypatch.setattr(nodes, "modele", RouteurSimule)
    monkeypatch.setattr(nodes, "creer_agent_garantie", AgentSimule)
    monkeypatch.setattr(nodes, "creer_agent_documentaire", documentaire)

    async def executer():
        graphe = graph.construire_graphe()
        return [
            maj
            async for maj in graphe.astream(
                {
                    "question": "Question complète",
                    "photo_reference": "photo_test",
                    "utilisateur": {
                        "identifiant": "tech.casa",
                        "role": "technicien",
                        "sites": ["CASA"],
                    },
                },
                stream_mode="updates",
            )
        ]

    mises_a_jour = asyncio.run(executer())
    assert [next(iter(maj)) for maj in mises_a_jour] == [
        "orchestrateur",
        f"agent_{'documentaire' if categorie == 'documentation' else 'garantie'}",
        "orchestrateur",
    ]
    assert mises_a_jour[-1]["orchestrateur"]["destination"] == "fin"
    assert appels.count("routage") == 1
    assert len(appels) == 2
    assert ("photo_reference : photo_test" in appels[1]) == (
        categorie == "documentation"
    )


def test_interroger_suit_les_etapes_et_exige_une_reponse(monkeypatch):
    class GrapheSimule:
        def __init__(self, reponse):
            self.reponse = reponse

        async def astream(self, etat, configuration, stream_mode):
            assert stream_mode == "updates"
            assert etat == {"question": "Q", "photo_reference": "photo"}
            assert configuration["configurable"]["thread_id"]
            yield {"orchestrateur": {"destination": "documentation"}}
            yield {"agent_documentaire": {"reponse": self.reponse}}
            yield {"orchestrateur": {"destination": "fin"}}

        async def aget_state(self, configuration):
            return SimpleNamespace(values={"reponse": self.reponse}, interrupts=())

    monkeypatch.setattr(graph, "MEMOIRE", InMemorySaver())
    monkeypatch.setattr(
        graph, "construire_graphe", lambda memoire=None: GrapheSimule("R")
    )
    suivis = []
    resultat = asyncio.run(graph.interroger("Q", "photo", suivi=suivis.append))
    assert {cle: resultat[cle] for cle in ("reponse", "parcours", "statut")} == {
        "reponse": "R",
        "parcours": ["Orchestrateur", "Agent documentaire", "Orchestrateur", "END"],
        "statut": "terminee",
    }
    assert resultat["brouillon"] is None and resultat["conversation_id"]
    assert suivis == ["Orchestrateur", "Agent documentaire", "Orchestrateur"]

    monkeypatch.setattr(
        graph, "construire_graphe", lambda memoire=None: GrapheSimule("")
    )
    with pytest.raises(RuntimeError, match="sans réponse"):
        asyncio.run(graph.interroger("Q", "photo"))
