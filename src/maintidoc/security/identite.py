"""Identité de l'appelant de l'API : clé d'accès d'un compte, rôle et sites.

Chaque route en dépend ; les droits sont vérifiés ici, côté serveur, jamais d'après
ce que déclare le client.
"""

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from maintidoc.security import comptes

PREFIXE = "Bearer "


RESERVE_TECHNICIENS = "Action réservée aux techniciens."


@dataclass(frozen=True)
class Utilisateur:
    identifiant: str
    role: str
    sites: tuple[str, ...]

    def en_dict(self) -> dict:
        return {
            "identifiant": self.identifiant,
            "role": self.role,
            "sites": list(self.sites),
        }


def _refus(detail: str) -> HTTPException:
    return HTTPException(
        status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def utilisateur_courant(
    authorization: Annotated[str | None, Header()] = None,
) -> Utilisateur:
    cle = (authorization or "")[len(PREFIXE) :].strip()
    if not (authorization or "").startswith(PREFIXE) or not cle:
        raise _refus("Clé d'accès requise (en-tête Authorization: Bearer <clé>).")
    try:
        fiche = comptes.compte_par_cle(cle)
    except FileNotFoundError:
        raise _refus(
            "Aucun compte configuré : lancez uv run maintidoc-comptes init."
        ) from None
    if fiche is None:
        raise _refus("Clé d'accès invalide.")
    return Utilisateur(fiche["identifiant"], fiche["role"], tuple(fiche["sites"]))


def technicien(
    utilisateur: Annotated[Utilisateur, Depends(utilisateur_courant)],
) -> Utilisateur:
    if utilisateur.role != "technicien":
        raise HTTPException(status_code=403, detail=RESERVE_TECHNICIENS)
    return utilisateur
