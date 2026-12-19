"""API REST MAINTiDOC : point d'entrée unique de Streamlit et des futurs bots."""

import asyncio
import base64
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from qdrant_client.http.exceptions import ApiException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from maintidoc.agents.graph import interroger
from maintidoc.api.schemas import Compte, Reponse
from maintidoc.config import (
    API_URL,
    LONGUEUR_MAX_QUESTION,
    MCP_URL,
    OLLAMA_URL,
    QDRANT_URL,
)
from maintidoc.ingestion import uploads
from maintidoc.ingestion.uploads import trouver_photo
from maintidoc.mcp.client import indexer_manuels, message_erreur
from maintidoc.retrieval.figures import figures_reponse, sources_reponse
from maintidoc.retrieval.vector_store import manuels_indexes
from maintidoc.security.identite import Utilisateur, technicien, utilisateur_courant

app = FastAPI(
    title="MAINTiDOC",
    description="Questions documentaires sourcées, imports de manuels et de photos.",
)
Identite = Annotated[Utilisateur, Depends(utilisateur_courant)]
# Modifier le corpus partagé (import de PDF, indexation) est réservé aux techniciens.
Technicien = Annotated[Utilisateur, Depends(technicien)]

ADRESSE = urlsplit(API_URL)
HOTES_AUTORISES = sorted({"127.0.0.1", "localhost", ADRESSE.hostname or "127.0.0.1"})
ORIGINES_AUTORISEES = {
    f"{ADRESSE.scheme}://{hote}:{ADRESSE.port or 8010}" for hote in HOTES_AUTORISES
}


@app.middleware("http")
async def refuser_les_autres_sites(requete, suivant):
    # Un navigateur joint Origin aux requêtes d'un autre site : une page visitée
    # ne doit ni déposer de PDF dans le corpus ni lancer une indexation.
    origine = requete.headers.get("origin")
    if origine and origine not in ORIGINES_AUTORISEES:
        return JSONResponse({"detail": "Origine non autorisée."}, status_code=403)
    return await suivant(requete)


# Un nom d'hôte inconnu signale un rebond DNS vers cette API locale.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOTES_AUTORISES)


class Question(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=LONGUEUR_MAX_QUESTION
        ),
    ]
    photo_reference: str = ""


class Sante(BaseModel):
    statut: Literal["ok", "degrade"]
    services: dict[str, bool]


class DocumentImporte(BaseModel):
    nom: str


class PhotoImportee(BaseModel):
    reference: str


class DocumentsIndexes(BaseModel):
    documents: list[str]


class Message(BaseModel):
    message: str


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


@app.get("/moi", response_model=Compte)
def moi(utilisateur: Identite):
    return utilisateur.en_dict()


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
        raise HTTPException(
            status_code=503, detail=message_erreur(erreur, "question")
        ) from erreur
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


def enregistrer(fichier: UploadFile, extensions: set[str], formats: str) -> Path:
    nom = fichier.filename or ""
    if Path(nom).suffix.lower() not in extensions:
        raise HTTPException(status_code=422, detail=f"Formats acceptés : {formats}.")
    # Lire un octet de plus que la limite suffit à refuser un fichier trop gros.
    contenu = fichier.file.read(uploads.TAILLE_MAX + 1)
    try:
        return uploads.enregistrer_fichier(nom, contenu)
    except ValueError as erreur:
        raise HTTPException(status_code=422, detail=str(erreur)) from erreur


@app.post("/documents", response_model=DocumentImporte, status_code=201)
def importer_document(utilisateur: Technicien, fichier: Annotated[UploadFile, File()]):
    return {"nom": enregistrer(fichier, {".pdf"}, "PDF").name}


@app.post("/photos", response_model=PhotoImportee, status_code=201)
def importer_photo(utilisateur: Identite, fichier: Annotated[UploadFile, File()]):
    chemin = enregistrer(fichier, uploads.EXTENSIONS_IMAGES, "PNG, JPEG et WebP")
    return {"reference": chemin.name}


@app.get("/documents", response_model=DocumentsIndexes)
def lister_documents(utilisateur: Identite):
    try:
        return {"documents": manuels_indexes()}
    except (ApiException, ValueError) as erreur:
        raise HTTPException(
            status_code=503, detail=f"Qdrant indisponible : {erreur}"
        ) from erreur


@app.post("/index", response_model=Message)
async def indexer(utilisateur: Technicien):
    try:
        return {"message": await indexer_manuels()}
    except Exception as erreur:
        raise HTTPException(status_code=502, detail=message_erreur(erreur)) from erreur


def main():
    uvicorn.run(app, host=ADRESSE.hostname or "127.0.0.1", port=ADRESSE.port or 8010)


if __name__ == "__main__":
    main()
