"""Client MCP du serveur documentaire : outils distants, indexation et erreurs lisibles."""

from datetime import timedelta

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

from maintidoc.config import MCP_URL


def configuration(sse_read_timeout: float | None = None) -> dict:
    serveur = {"transport": "streamable_http", "url": MCP_URL}
    if sse_read_timeout is not None:
        serveur["sse_read_timeout"] = sse_read_timeout
    return {"documentation": serveur}


async def outil_distant(nom: str):
    outils = await MultiServerMCPClient(configuration()).get_tools()
    return next(outil for outil in outils if outil.name == nom)


def message_erreur(erreur):
    """Afficher la cause utile, y compris dans les groupes d'erreurs asynchrones."""
    if isinstance(erreur, BaseExceptionGroup):
        messages = dict.fromkeys(message_erreur(cause) for cause in erreur.exceptions)
        return "\n".join(messages)
    if isinstance(erreur, (httpx.TimeoutException, TimeoutError)):
        return (
            "Le délai d'attente de la connexion MCP est dépassé. L'indexation peut "
            "continuer côté serveur : attendez sa fin avant de la relancer. "
            "Redémarrez Streamlit pour charger le délai d'attente de 30 minutes."
        )
    if isinstance(erreur, httpx.ConnectError):
        return (
            f"Serveur MCP injoignable à {MCP_URL}. "
            "Démarrez-le avec : uv run maintidoc-mcp"
        )
    return str(erreur) or type(erreur).__name__


async def indexer_manuels():
    # L'index reste géré par le même processus que les recherches documentaires.
    client = MultiServerMCPClient(configuration(sse_read_timeout=1800))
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
