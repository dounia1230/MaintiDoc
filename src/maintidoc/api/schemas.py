"""Schémas de réponse partagés par l'API et par les exports d'entraînement."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Source(BaseModel):
    source: str
    page: int
    figure: str | None = None


class Compte(BaseModel):
    """Compte de l'appelant : rôle et sites, tels que l'API les vérifie."""

    identifiant: str
    role: str
    sites: list[str]


class Figure(BaseModel):
    legende: str
    contenu_base64: str


class ReponseDocumentaire(BaseModel):
    """Réponse fondée sur la documentation : texte, sources citées et réserves."""

    reponse: str
    sources: list[Source]
    incertitude: str | None = Field(
        None, description="ce qui reste incertain dans la réponse ; null si rien"
    )
    clarification: str | None = Field(
        None,
        description=(
            "question à poser au technicien quand la documentation ne suffit pas ; "
            "null sinon"
        ),
    )


class Brouillon(BaseModel):
    """Brouillon de ticket proposé au technicien, identifié par son empreinte."""

    id: str
    equipement: str
    titre: str
    description: str
    empreinte: str
    expire_le: datetime


class Ticket(BaseModel):
    id: str
    equipement: str
    titre: str
    deja_cree: bool = False


class Approbation(BaseModel):
    """Décision du technicien sur le brouillon affiché, désigné par son empreinte."""

    decision: Literal["approuver", "annuler"]
    empreinte: str


class Reponse(ReponseDocumentaire):
    """Réponse de /questions et de /approbation : réponse, parcours, figures et,
    pour la maintenance, le brouillon en attente ou le ticket créé."""

    parcours: list[str]
    figures: list[Figure]
    conversation_id: str
    statut: Literal["terminee", "approbation_requise"] = "terminee"
    brouillon: Brouillon | None = None
    ticket: Ticket | None = None
    erreur: str | None = None
