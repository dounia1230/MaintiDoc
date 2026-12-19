"""Démarrage du vrai serveur MCP de maintenance dans un fil, pour les tests."""

from maintidoc.mcp.maintenance_serveur import serveur_en_fil as serveur_maintenance

__all__ = ["serveur_maintenance"]
