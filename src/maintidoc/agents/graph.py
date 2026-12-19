"""Graphe LangGraph : l'agent spécialisé rend toujours la main à l'orchestrateur."""

from langgraph.graph import END, START, StateGraph

from maintidoc.agents import nodes
from maintidoc.agents.state import Etat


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
