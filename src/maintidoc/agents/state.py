"""État partagé du graphe LangGraph et décision de routage."""

from typing import Literal, TypedDict

from pydantic import BaseModel


class Etat(TypedDict, total=False):
    question: str
    photo_reference: str
    destination: str
    reponse: str


class Routage(BaseModel):
    categorie: Literal["documentation", "garantie"]
