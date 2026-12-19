"""Logique du service de maintenance simulé, sans transport MCP.

Chaque fonction reçoit l'utilisateur déjà authentifié par le serveur
({"identifiant", "role", "sites"}) et vérifie elle-même ses droits sur l'équipement.
"""

import hmac
import sqlite3

from maintidoc.database import maintenance
from maintidoc.security import jetons
from maintidoc.security.roles import peut_creer_ticket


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


def creer_ticket(
    utilisateur: dict,
    equipement_id: str,
    titre: str,
    description: str,
    jeton: str,
    maintenant: float | None = None,
) -> dict:
    """Crée le ticket d'un brouillon approuvé, au plus une fois par brouillon.

    Le jeton d'approbation, signé par l'API au clic, doit avoir été émis pour cet
    utilisateur, cet équipement et ce contenu exact. Un brouillon déjà transformé en
    ticket renvoie ce ticket (deja_cree), même après l'expiration du jeton.
    """
    equipement_id = normaliser(equipement_id)
    if not peut_creer_ticket(utilisateur["role"]):
        raise RefusMaintenance(
            "Accès refusé : votre compte ne peut pas créer de ticket."
        )
    with maintenance.connexion() as conn:
        verifier_acces(conn, utilisateur, equipement_id)
        try:
            charge = jetons.verifier(jeton, "approbation", verifier_expiration=False)
        except jetons.JetonInvalide as erreur:
            raise RefusMaintenance("Jeton d'approbation invalide.") from erreur
        if charge.get("utilisateur") != utilisateur["identifiant"]:
            raise RefusMaintenance(
                "Jeton d'approbation émis pour un autre utilisateur."
            )
        if charge.get("equipement") != equipement_id:
            raise RefusMaintenance("Jeton d'approbation émis pour un autre équipement.")
        empreinte = jetons.empreinte_brouillon(equipement_id, titre, description)
        if not hmac.compare_digest(str(charge.get("empreinte")), empreinte):
            raise RefusMaintenance(
                "Le contenu du ticket ne correspond pas au brouillon approuvé."
            )
        brouillon = str(charge.get("brouillon") or "")
        if not brouillon:
            raise RefusMaintenance("Jeton d'approbation invalide.")
        existant = maintenance.ticket_par_brouillon(conn, brouillon)
        if existant:
            return {**existant, "deja_cree": True}
        if jetons.expire(charge, maintenant):
            raise RefusMaintenance(
                "Jeton d'approbation expiré : approuvez de nouveau le brouillon."
            )
        try:
            ticket = maintenance.inserer_ticket(
                conn,
                equipement_id,
                titre,
                description,
                utilisateur["identifiant"],
                brouillon,
            )
        except sqlite3.IntegrityError:
            # Un clic simultané a créé le ticket entre la lecture et l'insertion.
            return {
                **maintenance.ticket_par_brouillon(conn, brouillon),
                "deja_cree": True,
            }
        return {**ticket, "deja_cree": False}
