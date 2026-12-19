"""Identité de l'appelant de l'API.

Sans comptes pour l'instant : chaque route en dépend déjà, pour que l'authentification
et les droits documentaires (étapes 3 et 4) s'ajoutent sans modifier les routes.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Utilisateur:
    identifiant: str


def utilisateur_courant() -> Utilisateur:
    return Utilisateur("anonyme")
