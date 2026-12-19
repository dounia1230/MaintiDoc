"""Logique du service de maintenance simulé, sans transport MCP.

Chaque fonction reçoit l'utilisateur déjà authentifié par le serveur
({"identifiant", "role", "sites"}) et vérifie elle-même ses droits sur l'équipement.
"""

import sqlite3

from maintidoc.database import maintenance


class RefusMaintenance(Exception):
    """Refus métier lisible par le technicien (droits, équipement, jeton)."""


def normaliser(equipement_id: str) -> str:
    return equipement_id.strip().upper()


def verifier_acces(
    conn: sqlite3.Connection, utilisateur: dict, equipement_id: str
) -> dict:
    """Fiche de l'équipement, si le compte est rattaché à son site."""
    fiche = maintenance.equipement(conn, equipement_id)
    if fiche is None:
        raise RefusMaintenance(f"Équipement inconnu : {equipement_id}.")
    if fiche["site"] not in utilisateur["sites"]:
        raise RefusMaintenance(
            f"Accès refusé : {equipement_id} n'est pas rattaché à un site de votre compte."
        )
    return fiche


def historique_equipement(utilisateur: dict, equipement_id: str) -> dict:
    equipement_id = normaliser(equipement_id)
    with maintenance.connexion() as conn:
        fiche = verifier_acces(conn, utilisateur, equipement_id)
        return {
            "equipement": fiche,
            "interventions": maintenance.interventions(conn, equipement_id),
        }


def tickets_ouverts_equipement(utilisateur: dict, equipement_id: str) -> dict:
    equipement_id = normaliser(equipement_id)
    with maintenance.connexion() as conn:
        verifier_acces(conn, utilisateur, equipement_id)
        return {
            "equipement": equipement_id,
            "tickets": maintenance.tickets_ouverts(conn, equipement_id),
        }
