"""Rôles de MAINTiDOC, du moins au plus étendu : technicien, chef_equipe, admin.

Un rôle lit les documents de son niveau et des niveaux inférieurs. Tous peuvent créer
un ticket sur leurs sites ; seuls chef_equipe et admin modifient le corpus partagé.
"""

ROLES = ("technicien", "chef_equipe", "admin")
NIVEAUX = {role: niveau for niveau, role in enumerate(ROLES, start=1)}


def niveau(role: str) -> int:
    return NIVEAUX.get(role, 0)


def droits_lisibles(role: str) -> list[str]:
    """Valeurs de droits_acces qu'un rôle peut lire ; vide pour un rôle inconnu."""
    return [droit for droit in ROLES if 0 < niveau(droit) <= niveau(role)]


def peut_lire(role: str, droits_acces: str) -> bool:
    return droits_acces in droits_lisibles(role)


def peut_creer_ticket(role: str) -> bool:
    return niveau(role) >= NIVEAUX["technicien"]


def peut_modifier_corpus(role: str) -> bool:
    return niveau(role) >= NIVEAUX["chef_equipe"]
