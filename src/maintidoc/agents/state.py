"""État partagé du graphe LangGraph et décision de routage."""

from typing import Literal, TypedDict

from pydantic import BaseModel


class Etat(TypedDict, total=False):
    question: str
    photo_reference: str
    destination: str
    reponse: str
    # Branche maintenance. L'utilisateur est posé par l'API, jamais par le modèle.
    utilisateur: dict
    equipement: str
    donnees_maintenance: dict
    brouillon: dict
    decision: str
    jeton: str | None
    ticket: dict
    clarification: str
    erreur: str | None


class Routage(BaseModel):
    categorie: Literal["documentation", "garantie", "maintenance"]
