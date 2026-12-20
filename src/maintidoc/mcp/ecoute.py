"""Adresse d'écoute et protection contre le rebond DNS des serveurs MCP.

En local, les serveurs écoutent sur 127.0.0.1 (MCP_ECOUTE). Dans Docker Compose, ils
écoutent sur 0.0.0.0 et sont appelés par le nom du service (http://mcp:24001/mcp) :
ce nom s'ajoute aux hôtes acceptés, et tout autre en-tête Host est refusé (421).
"""

from urllib.parse import urlsplit

from mcp.server.transport_security import TransportSecuritySettings

LOCAUX = ["127.0.0.1", "localhost", "[::1]"]


def parametres_ecoute(url: str, ecoute: str, port_par_defaut: int) -> dict:
    """host, port et transport_security de FastMCP, d'après l'URL appelée par les clients."""
    adresse = urlsplit(url)
    nom = adresse.hostname or "127.0.0.1"
    hotes = LOCAUX + ([nom] if nom not in ("127.0.0.1", "localhost", "::1") else [])
    return {
        "host": ecoute,
        "port": adresse.port or port_par_defaut,
        "transport_security": TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"{hote}:*" for hote in hotes],
            allowed_origins=[f"http://{hote}:*" for hote in hotes],
        ),
    }
