"""Identité de l'appelant d'un serveur MCP, d'après l'assertion signée par l'API.

Les deux serveurs (documentation et maintenance) ne font confiance ni à l'agent ni au
client : le rôle et les sites sont relus dans data/securite/comptes.sqlite.
"""

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError

from maintidoc.security import comptes, jetons

PREFIXE = "Bearer "
IDENTITE_INVALIDE = (
    "Identité absente ou invalide : la requête doit venir de l'API MAINTiDOC."
)


def utilisateur_de_la_requete(ctx: Context) -> dict:
    """Compte de l'appelant, d'après l'assertion signée et le fichier des comptes."""
    entete = ctx.request_context.request.headers.get("authorization") or ""
    if not entete.startswith(PREFIXE):
        raise ToolError(IDENTITE_INVALIDE)
    try:
        charge = jetons.verifier(entete[len(PREFIXE) :], "identite")
        fiche = comptes.compte(str(charge.get("utilisateur")))
    except jetons.SecretAbsent as erreur:
        raise ToolError(str(erreur)) from erreur
    except jetons.JetonInvalide as erreur:
        raise ToolError(IDENTITE_INVALIDE) from erreur
    except FileNotFoundError as erreur:
        raise ToolError(
            "Aucun compte configuré : lancez uv run maintidoc-comptes init."
        ) from erreur
    if fiche is None:
        raise ToolError(IDENTITE_INVALIDE)
    return fiche
