"""Publication des outils documentaires MAINTiDOC en MCP Streamable HTTP.

Chaque appel porte, en en-tête Authorization, l'assertion d'identité signée par l'API.
Le serveur relit le rôle du compte : la recherche ne voit que les documents dont
droits_acces est lisible par ce rôle, et seuls les gestionnaires du corpus indexent.
"""

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from maintidoc.config import MCP_ECOUTE, MCP_URL
from maintidoc.mcp import tools
from maintidoc.mcp.ecoute import parametres_ecoute
from maintidoc.mcp.identite import utilisateur_de_la_requete
from maintidoc.security.identite import RESERVE_GESTION_CORPUS
from maintidoc.security.roles import droits_lisibles, peut_modifier_corpus

mcp = FastMCP(
    name="maintidoc-documentation",
    stateless_http=True,
    json_response=True,
    **parametres_ecoute(MCP_URL, MCP_ECOUTE, 24001),
)


@mcp.tool()
async def indexer_manuels(ctx: Context) -> str:
    """Indexer les PDF de data/documents ou attendre l'indexation déjà en cours."""
    utilisateur = utilisateur_de_la_requete(ctx)
    if not peut_modifier_corpus(utilisateur["role"]):
        raise ToolError(RESERVE_GESTION_CORPUS)
    return await tools.indexer_manuels()


@mcp.tool()
async def rag_multimodal(question: str, ctx: Context, photo_reference: str = "") -> str:
    """Dépanner un appareil à partir des manuels et d'une éventuelle photo dans data/images.

    Transmettre la question complète et la référence exacte de la photo si elle est fournie.
    Renvoie une réponse en français accompagnée des sources (manuel, page, figure).
    """
    utilisateur = utilisateur_de_la_requete(ctx)
    return await tools.rag_multimodal(
        question, photo_reference, droits=droits_lisibles(utilisateur["role"])
    )


def main():
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
