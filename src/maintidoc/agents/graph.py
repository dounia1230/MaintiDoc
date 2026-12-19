"""Graphe LangGraph : l'orchestrateur route, chaque branche lui rend la main.

La branche maintenance peut s'interrompre pour l'approbation d'un brouillon de
ticket : le fil de la conversation est alors gardé en mémoire (MEMOIRE) et reprend
avec reprendre(). Un parcours sans brouillon libère son fil dès la fin.
"""

import uuid
from collections.abc import Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from maintidoc.agents import maintenance, nodes
from maintidoc.agents.state import Etat

ETAPES = {
    "orchestrateur": "Orchestrateur",
    "agent_documentaire": "Agent documentaire",
    "agent_garantie": "Agent garantie",
    "identifier_equipement": "Identification de l'équipement",
    "consulter_maintenance": "Consultation de la maintenance",
    "analyser_demande": "Analyse de la demande",
    "attendre_approbation": "Décision du technicien",
    "enregistrer_ticket": "Création du ticket",
}
# Un nœud interrompu n'émet pas de mise à jour : LangGraph signale l'attente par
# l'événement __interrupt__, affiché comme une étape.
ATTENTE = "Attente d'approbation"
# Fils en attente d'approbation ; perdus au redémarrage de l'API (le brouillon
# expire en 15 minutes et le serveur de maintenance garantit l'idempotence).
MEMOIRE = InMemorySaver()


def _si(champ: str, alors: str, sinon: str):
    return lambda etat: alors if etat.get(champ) else sinon


def construire_graphe(memoire=None):
    graphe = StateGraph(Etat)
    graphe.add_node("orchestrateur", nodes.creer_orchestrateur())
    graphe.add_node("agent_documentaire", nodes.agent_documentaire)
    graphe.add_node("agent_garantie", nodes.agent_garantie)
    graphe.add_node("identifier_equipement", maintenance.identifier_equipement)
    graphe.add_node("consulter_maintenance", maintenance.consulter_maintenance)
    graphe.add_node("analyser_demande", maintenance.analyser_demande)
    graphe.add_node("attendre_approbation", maintenance.attendre_approbation)
    graphe.add_node("enregistrer_ticket", maintenance.enregistrer_ticket)
    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges(
        "orchestrateur",
        lambda etat: etat["destination"],
        {
            "documentation": "agent_documentaire",
            "garantie": "agent_garantie",
            "maintenance": "identifier_equipement",
            "fin": END,
        },
    )
    graphe.add_edge("agent_documentaire", "orchestrateur")
    graphe.add_edge("agent_garantie", "orchestrateur")
    graphe.add_conditional_edges(
        "identifier_equipement",
        _si("reponse", "orchestrateur", "consulter_maintenance"),
        ["orchestrateur", "consulter_maintenance"],
    )
    graphe.add_conditional_edges(
        "consulter_maintenance",
        _si("reponse", "orchestrateur", "analyser_demande"),
        ["orchestrateur", "analyser_demande"],
    )
    graphe.add_conditional_edges(
        "analyser_demande",
        _si("brouillon", "attendre_approbation", "orchestrateur"),
        ["attendre_approbation", "orchestrateur"],
    )
    graphe.add_conditional_edges(
        "attendre_approbation",
        lambda etat: (
            "enregistrer_ticket"
            if etat.get("decision") == "approuver"
            else "orchestrateur"
        ),
        ["enregistrer_ticket", "orchestrateur"],
    )
    graphe.add_conditional_edges(
        "enregistrer_ticket",
        _si("erreur", "attendre_approbation", "orchestrateur"),
        ["attendre_approbation", "orchestrateur"],
    )
    return graphe.compile(checkpointer=memoire)


def _configuration(conversation_id: str) -> dict:
    return {"configurable": {"thread_id": conversation_id}}


async def _parcourir(graphe, entree, configuration, suivi) -> list[str]:
    parcours = []
    async for mise_a_jour in graphe.astream(
        entree, configuration, stream_mode="updates"
    ):
        for nom in mise_a_jour:
            etape = ATTENTE if nom == "__interrupt__" else ETAPES.get(nom)
            if etape is None:
                continue
            parcours.append(etape)
            if suivi:
                suivi(etape)
    return parcours


def _resultat(
    conversation_id: str, valeurs: dict, parcours: list[str], en_attente: bool
) -> dict:
    return {
        "conversation_id": conversation_id,
        "statut": "approbation_requise" if en_attente else "terminee",
        "reponse": valeurs.get("reponse", ""),
        "parcours": parcours if en_attente else [*parcours, "END"],
        "brouillon": valeurs.get("brouillon") if en_attente else None,
        "ticket": valeurs.get("ticket"),
        "clarification": valeurs.get("clarification"),
        "erreur": valeurs.get("erreur") if en_attente else None,
    }


async def interroger(
    question: str,
    photo_reference: str = "",
    suivi: Callable[[str], None] | None = None,
    utilisateur: dict | None = None,
) -> dict:
    """Parcourir le graphe pour une question ; s'arrête sur un brouillon à approuver."""
    graphe = construire_graphe(MEMOIRE)
    conversation_id = uuid.uuid4().hex
    configuration = _configuration(conversation_id)
    etat = {"question": question, "photo_reference": photo_reference}
    if utilisateur:
        etat["utilisateur"] = utilisateur
    parcours = await _parcourir(graphe, etat, configuration, suivi)
    instantane = await graphe.aget_state(configuration)
    en_attente = bool(instantane.interrupts)
    resultat = _resultat(conversation_id, instantane.values, parcours, en_attente)
    if not instantane.values.get("brouillon"):
        await MEMOIRE.adelete_thread(conversation_id)
    if not resultat["reponse"]:
        raise RuntimeError(
            "Le parcours s'est terminé sans réponse. Merci de réessayer."
        )
    return resultat


async def reprendre(
    conversation_id: str,
    decision: dict,
    suivi: Callable[[str], None] | None = None,
) -> dict:
    """Reprendre un fil en attente : {"decision": "annuler"} ou approuver avec jeton."""
    graphe = construire_graphe(MEMOIRE)
    configuration = _configuration(conversation_id)
    parcours = await _parcourir(graphe, Command(resume=decision), configuration, suivi)
    instantane = await graphe.aget_state(configuration)
    return _resultat(
        conversation_id, instantane.values, parcours, bool(instantane.interrupts)
    )


async def etat_conversation(conversation_id: str) -> dict | None:
    """Propriétaire, brouillon et attente d'un fil ; None s'il est inconnu."""
    graphe = construire_graphe(MEMOIRE)
    instantane = await graphe.aget_state(_configuration(conversation_id))
    valeurs = instantane.values
    if not valeurs:
        return None
    en_attente = bool(instantane.interrupts)
    if not en_attente and instantane.next:
        # Parcours interrompu par une panne, ni en attente ni terminé : le brouillon
        # ne peut plus être approuvé, il faut reposer la question.
        return None
    return {
        "utilisateur": valeurs.get("utilisateur"),
        "brouillon": valeurs.get("brouillon"),
        "en_attente": en_attente,
        "resultat": None
        if en_attente
        else _resultat(conversation_id, valeurs, [], False),
    }
