"""Schémas de réponse partagés par l'API et par les exports d'entraînement."""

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


class Reponse(ReponseDocumentaire):
    """Réponse de /questions : la réponse documentaire, le parcours et les figures."""

    parcours: list[str]
    figures: list[Figure]
