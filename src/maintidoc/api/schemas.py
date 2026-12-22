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


class FicheEquipement(BaseModel):
    id: str
    famille: str
    modele: str
    numero_serie: str
    site: str
    mise_en_service: str


class Intervention(BaseModel):
    date: str
    type: str
    resume: str
    intervenant: str


class HistoriqueEquipement(BaseModel):
    """Historique d'un équipement, du plus récent au plus ancien."""

    equipement: FicheEquipement
    interventions: list[Intervention]


class TicketOuvert(BaseModel):
    id: str
    equipement: str
    titre: str
    description: str
    statut: str
    cree_par: str
    cree_le: str


class TicketsOuverts(BaseModel):
    equipement: str
    tickets: list[TicketOuvert]


class Figure(BaseModel):
    legende: str
    contenu_base64: str
    # Vrai pour une figure d'une page citée dans la réponse (envoyée par les bots).
    citee: bool = False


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
