"""Graphe LangGraph : l'agent spécialisé rend toujours la main à l'orchestrateur."""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from maintidoc.agents import nodes
from maintidoc.agents.state import Etat

ETAPES = {
    "orchestrateur": "Orchestrateur",
    "agent_documentaire": "Agent documentaire",
    "agent_garantie": "Agent garantie",
}


def construire_graphe():
    graphe = StateGraph(Etat)
    graphe.add_node("orchestrateur", nodes.creer_orchestrateur())
    graphe.add_node("agent_documentaire", nodes.agent_documentaire)
    graphe.add_node("agent_garantie", nodes.agent_garantie)
    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges(
        "orchestrateur",
        lambda etat: etat["destination"],
        {
            "documentation": "agent_documentaire",
            "garantie": "agent_garantie",
            "fin": END,
        },
    )
    graphe.add_edge("agent_documentaire", "orchestrateur")
    graphe.add_edge("agent_garantie", "orchestrateur")
    return graphe.compile()


async def interroger(
    question: str,
    photo_reference: str = "",
    suivi: Callable[[str], None] | None = None,
) -> dict:
    """Parcourir le graphe pour une question et renvoyer la réponse et les étapes suivies."""
    graphe = construire_graphe()
    etat = {"question": question, "photo_reference": photo_reference}
    reponse, parcours = "", []
    async for mise_a_jour in graphe.astream(etat, stream_mode="updates"):
        for nom, valeurs in mise_a_jour.items():
            parcours.append(ETAPES[nom])
            if suivi:
                suivi(ETAPES[nom])
            if valeurs.get("reponse"):
                reponse = valeurs["reponse"]
    if not reponse:
        raise RuntimeError(
            "Le parcours s'est terminé sans réponse. Merci de réessayer."
        )
    return {"reponse": reponse, "parcours": [*parcours, "END"]}
