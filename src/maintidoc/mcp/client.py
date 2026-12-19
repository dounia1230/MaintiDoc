"""Clients MCP : serveur documentaire et service de maintenance, erreurs lisibles."""

import json
import re
from datetime import timedelta

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

from maintidoc.config import MAINTENANCE_MCP_URL, MCP_URL
from maintidoc.security import jetons

PREFIXE_ERREUR_OUTIL = re.compile(r"^Error executing tool [^:]+: ")


def entetes_identite(identifiant: str) -> dict:
    """Assertion d'identité signée : chaque serveur MCP relit lui-même les droits."""
    try:
        jeton = jetons.jeton_identite(identifiant)
    except jetons.SecretAbsent as erreur:
        raise RuntimeError(str(erreur)) from erreur
    return {"Authorization": f"Bearer {jeton}"}


def configuration(identifiant: str, sse_read_timeout: float | None = None) -> dict:
    serveur = {
        "transport": "streamable_http",
        "url": MCP_URL,
        "headers": entetes_identite(identifiant),
    }
    if sse_read_timeout is not None:
        serveur["sse_read_timeout"] = sse_read_timeout
    return {"documentation": serveur}


async def outil_distant(nom: str, identifiant: str):
    outils = await MultiServerMCPClient(configuration(identifiant)).get_tools()
    return next(outil for outil in outils if outil.name == nom)


def message_erreur(erreur, operation="indexation"):
    """Afficher la cause utile, y compris dans les groupes d'erreurs asynchrones.

    operation vaut "indexation" ou "question" : seul le conseil en cas de délai dépassé change.
    """
    if isinstance(erreur, BaseExceptionGroup):
        messages = dict.fromkeys(
            message_erreur(cause, operation) for cause in erreur.exceptions
        )
        return "\n".join(messages)
    if isinstance(erreur, (httpx.TimeoutException, TimeoutError)):
        if operation == "question":
            return (
                "Le délai d'attente est dépassé pendant la préparation de la réponse : "
                "le modèle local ou le serveur MCP est occupé. Réessayez dans quelques instants."
            )
        return (
            "Le délai d'attente de la connexion MCP est dépassé. L'indexation peut "
            "continuer côté serveur : attendez sa fin avant de la relancer."
        )
    if isinstance(erreur, httpx.ConnectError):
        return (
            f"Serveur MCP injoignable à {MCP_URL}. "
            "Démarrez-le avec : uv run maintidoc-mcp"
        )
    return str(erreur) or type(erreur).__name__


async def indexer_manuels(identifiant: str):
    # L'index reste géré par le même processus que les recherches documentaires.
    client = MultiServerMCPClient(configuration(identifiant, sse_read_timeout=1800))
    try:
        async with client.session("documentation") as session:
            resultat = await session.call_tool(
                "indexer_manuels", {}, read_timeout_seconds=timedelta(minutes=30)
            )
    except Exception as erreur:
        raise RuntimeError(message_erreur(erreur)) from erreur
    texte = "\n".join(bloc.text for bloc in resultat.content if bloc.type == "text")
    if resultat.isError:
        raise RuntimeError(texte)
    return texte


def configuration_maintenance(identifiant: str) -> dict:
    """Connexion au service de maintenance, avec l'identité signée de l'utilisateur."""
    return {
        "maintenance": {
            "transport": "streamable_http",
            "url": MAINTENANCE_MCP_URL,
            "headers": entetes_identite(identifiant),
        }
    }


def _contient(erreur: BaseException, attendu: type) -> bool:
    if isinstance(erreur, BaseExceptionGroup):
        return any(_contient(cause, attendu) for cause in erreur.exceptions)
    return isinstance(erreur, attendu)


async def appeler_maintenance(identifiant: str, outil: str, arguments: dict) -> dict:
    """Appel d'un outil de maintenance par du code, jamais par le modèle."""
    configuration = configuration_maintenance(identifiant)
    try:
        async with MultiServerMCPClient(configuration).session(
            "maintenance"
        ) as session:
            resultat = await session.call_tool(outil, arguments)
    except Exception as erreur:
        if _contient(erreur, httpx.ConnectError):
            raise RuntimeError(
                f"Serveur de maintenance injoignable à {MAINTENANCE_MCP_URL}. "
                "Démarrez-le avec : uv run maintidoc-maintenance"
            ) from erreur
        raise RuntimeError(message_erreur(erreur, "question")) from erreur
    texte = "\n".join(bloc.text for bloc in resultat.content if bloc.type == "text")
    if resultat.isError:
        raise RuntimeError(PREFIXE_ERREUR_OUTIL.sub("", texte))
    if not texte:
        return dict(resultat.structuredContent or {})
    try:
        return json.loads(texte)
    except ValueError as erreur:
        raise RuntimeError(
            f"Réponse illisible du serveur de maintenance pour {outil}."
        ) from erreur


async def historique(identifiant: str, equipement: str) -> dict:
    return await appeler_maintenance(
        identifiant, "get_equipment_history", {"equipment_id": equipement}
    )


async def tickets_ouverts(identifiant: str, equipement: str) -> dict:
    return await appeler_maintenance(
        identifiant, "get_open_tickets", {"equipment_id": equipement}
    )


async def creer_ticket(
    identifiant: str, equipement: str, titre: str, description: str, jeton: str
) -> dict:
    return await appeler_maintenance(
        identifiant,
        "create_ticket",
        {
            "equipment_id": equipement,
            "title": titre,
            "description": description,
            "approval_token": jeton,
        },
    )
