"""API REST MAINTiDOC : point d'entrée unique de Streamlit et des futurs bots."""

import asyncio
import base64
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from maintidoc.agents.graph import interroger
from maintidoc.config import API_URL, MCP_URL, OLLAMA_URL, QDRANT_URL
from maintidoc.ingestion.uploads import trouver_photo
from maintidoc.mcp.client import message_erreur
from maintidoc.retrieval.figures import figures_reponse, sources_reponse
from maintidoc.security.identite import Utilisateur, utilisateur_courant

app = FastAPI(
    title="MAINTiDOC",
    description="Questions documentaires sourcées, imports de manuels et de photos.",
)
Identite = Annotated[Utilisateur, Depends(utilisateur_courant)]


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    photo_reference: str = ""


class Source(BaseModel):
    source: str
    page: int
    figure: str | None = None


class Figure(BaseModel):
    legende: str
    contenu_base64: str


class Reponse(BaseModel):
    reponse: str
    parcours: list[str]
    sources: list[Source]
    figures: list[Figure]


class Sante(BaseModel):
    statut: Literal["ok", "degrade"]
    services: dict[str, bool]


async def verifier_services(client: httpx.AsyncClient) -> dict[str, bool]:
    """Un service est joignable dès qu'il renvoie une réponse HTTP, même une erreur."""
    adresses = {
        "ollama": f"{OLLAMA_URL}/api/tags",
        "qdrant": f"{QDRANT_URL}/readyz",
        "mcp": MCP_URL,
    }

    async def joignable(url):
        try:
            await client.get(url)
        except httpx.HTTPError:
            return False
        return True

    resultats = await asyncio.gather(*(joignable(url) for url in adresses.values()))
    return dict(zip(adresses, resultats))


@app.get("/health", response_model=Sante)
async def sante(utilisateur: Identite):
    async with httpx.AsyncClient(timeout=2) as client:
        services = await verifier_services(client)
    statut = "ok" if all(services.values()) else "degrade"
    return {"statut": statut, "services": services}


@app.post("/questions", response_model=Reponse)
async def poser_question(demande: Question, utilisateur: Identite):
    # Une référence invalide est signalée avant tout appel au modèle.
    if demande.photo_reference:
        try:
            trouver_photo(demande.photo_reference)
        except FileNotFoundError as erreur:
            raise HTTPException(status_code=404, detail=str(erreur)) from erreur
    try:
        resultat = await interroger(demande.question, demande.photo_reference)
    except Exception as erreur:
        raise HTTPException(status_code=503, detail=message_erreur(erreur)) from erreur
    figures = [
        {
            "legende": figure["legende"],
            "contenu_base64": base64.b64encode(figure["contenu"]).decode(),
        }
        for figure in figures_reponse(resultat["reponse"])
    ]
    return {
        **resultat,
        "sources": sources_reponse(resultat["reponse"]),
        "figures": figures,
    }


def main():
    adresse = urlsplit(API_URL)
    uvicorn.run(app, host=adresse.hostname or "127.0.0.1", port=adresse.port or 8000)


if __name__ == "__main__":
    main()
