"""Démarrage du vrai serveur MCP de maintenance dans un fil, pour les tests."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from maintidoc.mcp import maintenance_serveur as serveur


@contextmanager
def serveur_maintenance() -> Iterator[str]:
    """URL d'un serveur de maintenance local, arrêté en sortie de bloc."""
    # Le gestionnaire de sessions HTTP de FastMCP ne démarre qu'une fois par
    # instance : on en recrée un pour chaque serveur de test.
    serveur.mcp._session_manager = None
    http = uvicorn.Server(
        uvicorn.Config(
            serveur.mcp.streamable_http_app(),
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
            raise RuntimeError("Le serveur de maintenance de test n'a pas démarré.")
        time.sleep(0.02)
    port = http.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        http.should_exit = True
        fil.join(timeout=10)
