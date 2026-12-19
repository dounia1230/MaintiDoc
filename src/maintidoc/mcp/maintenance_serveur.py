"""Serveur MCP de démonstration simulant le service de maintenance (L3.2).

Chaque appel doit porter, en en-tête Authorization, une assertion d'identité signée
par l'API MAINTiDOC : le serveur ne fait confiance ni à l'agent ni au client. Le rôle
et les sites du compte sont relus dans la base des comptes (data/securite/comptes.sqlite).

Lancement : uv run maintidoc-maintenance [--reinitialiser]
"""

import argparse
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from maintidoc.database import maintenance
from maintidoc.mcp import maintenance_outils as outils
from maintidoc.security import comptes, jetons

PREFIXE = "Bearer "
IDENTITE_INVALIDE = (
    "Identité absente ou invalide : la requête doit venir de l'API MAINTiDOC."
)

mcp = FastMCP(
    name="maintidoc-maintenance",
    host="127.0.0.1",
    port=24002,
    stateless_http=True,
    json_response=True,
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


def _executer(fonction, *arguments):
    try:
        return fonction(*arguments)
    except (outils.RefusMaintenance, jetons.SecretAbsent) as erreur:
        raise ToolError(str(erreur)) from erreur


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> dict:
    """Fiche d'un équipement et ses interventions passées, de la plus récente à la plus ancienne."""
    utilisateur = utilisateur_de_la_requete(ctx)
    return _executer(outils.historique_equipement, utilisateur, equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> dict:
    """Tickets encore ouverts pour un équipement."""
    utilisateur = utilisateur_de_la_requete(ctx)
    return _executer(outils.tickets_ouverts_equipement, utilisateur, equipment_id)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    ctx: Context,
) -> dict:
    """Crée un ticket approuvé par un technicien ; un même brouillon ne crée qu'un ticket."""
    utilisateur = utilisateur_de_la_requete(ctx)
    return _executer(
        outils.creer_ticket,
        utilisateur,
        equipment_id,
        title,
        description,
        approval_token,
    )


@contextmanager
def serveur_en_fil() -> Iterator[str]:
    """Serveur local sur un port libre, dans un fil : démonstration et tests.

    Renvoie l'URL MCP ; le serveur s'arrête en sortie de bloc.
    """
    # Le gestionnaire de sessions HTTP de FastMCP ne démarre qu'une fois par
    # instance : on en recrée un pour chaque serveur.
    mcp._session_manager = None
    http = uvicorn.Server(
        uvicorn.Config(
            mcp.streamable_http_app(),
            host="127.0.0.1",
            port=0,
            log_level="critical",
        )
    )
    fil = threading.Thread(target=http.run, daemon=True)
    fil.start()
    limite = time.monotonic() + 10
    while not http.started:
        if not fil.is_alive() or time.monotonic() > limite:
            raise RuntimeError("Le serveur de maintenance local n'a pas démarré.")
        time.sleep(0.02)
    port = http.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        http.should_exit = True
        fil.join(timeout=10)


def main(argv: list[str] | None = None) -> None:
    analyse = argparse.ArgumentParser(
        prog="maintidoc-maintenance",
        description="Serveur MCP simulant le service de maintenance (127.0.0.1:24002).",
    )
    analyse.add_argument(
        "--reinitialiser",
        action="store_true",
        help="recrée la base depuis data/maintenance/parc_demo.json",
    )
    options = analyse.parse_args(argv)
    maintenance.initialiser(reinitialiser=options.reinitialiser)
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
