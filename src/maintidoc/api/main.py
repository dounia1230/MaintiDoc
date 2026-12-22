"""API REST MAINTiDOC : point d'entrée unique de Streamlit et des futurs bots."""

import asyncio
import base64
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from qdrant_client.http.exceptions import ApiException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from maintidoc.agents.graph import etat_conversation, interroger, reprendre
from maintidoc.api.schemas import (
    Approbation,
    Compte,
    HistoriqueEquipement,
    Reponse,
    TicketsOuverts,
)
from maintidoc.config import (
    API_URL,
    LIMITE_QUESTIONS_MINUTE,
    LIMITE_REQUETES_MINUTE,
    LONGUEUR_MAX_QUESTION,
    MCP_URL,
    OLLAMA_URL,
    QDRANT_URL,
)
from maintidoc.ingestion import uploads
from maintidoc.ingestion.uploads import trouver_photo
from maintidoc.mcp.client import (
    historique,
    indexer_manuels,
    message_erreur,
    tickets_ouverts,
)
from maintidoc.retrieval.figures import (
    figures_reponse,
    reserves_reponse,
    sources_reponse,
)
from maintidoc.retrieval.vector_store import manuels_indexes
from maintidoc.security import liaisons
from maintidoc.security.identite import (
    Utilisateur,
    gestionnaire_corpus,
    utilisateur_courant,
)
from maintidoc.security.jetons import SecretAbsent, jeton_approbation
from maintidoc.security.limites import LimiteDebit
from maintidoc.security.roles import droits_lisibles, peut_creer_ticket

app = FastAPI(
    title="MAINTiDOC",
    description="Questions documentaires sourcées, imports de manuels et de photos.",
)
# Limites par compte : toutes les requêtes authentifiées, et plus bas les questions,
# qui sollicitent le modèle.
LIMITE_REQUETES = LimiteDebit(LIMITE_REQUETES_MINUTE, 60)
LIMITE_QUESTIONS = LimiteDebit(LIMITE_QUESTIONS_MINUTE, 60)
# Essais de code de liaison, par adresse : un code de 8 caractères ne se devine pas.
LIMITE_LIAISONS = LimiteDebit(10, 60)


def refuser_si_trop(limite: LimiteDebit, cle: str) -> None:
    attente = limite.attente(cle)
    if attente > 0:
        secondes = math.ceil(attente)
        raise HTTPException(
            status_code=429,
            detail=f"Trop de requêtes : réessayez dans {secondes} s.",
            headers={"Retry-After": str(secondes)},
        )


def utilisateur_limite(
    utilisateur: Annotated[Utilisateur, Depends(utilisateur_courant)],
) -> Utilisateur:
    refuser_si_trop(LIMITE_REQUETES, utilisateur.identifiant)
    return utilisateur


Identite = Annotated[Utilisateur, Depends(utilisateur_limite)]


def question_limitee(utilisateur: Identite) -> Utilisateur:
    refuser_si_trop(LIMITE_QUESTIONS, utilisateur.identifiant)
    return utilisateur


# Modifier le corpus partagé (import de PDF, indexation) : chef d'équipe ou admin.
GestionnaireCorpus = Annotated[Utilisateur, Depends(gestionnaire_corpus)]

# Un verrou par conversation : deux clics simultanés ne reprennent le fil qu'une fois.
VERROUS: dict[str, asyncio.Lock] = {}
BROUILLON_INTROUVABLE = (
    "Brouillon introuvable ou expiré (l'API a pu redémarrer) : reposez la question."
)
AUTRE_COMPTE = "Ce brouillon appartient à un autre compte."
BROUILLON_CHANGE = "Le brouillon a changé : vérifiez le contenu affiché et recommencez."
BROUILLON_EXPIRE = "Brouillon expiré (15 minutes) : reposez la question."
ROLE_SANS_TICKET = "Votre rôle ne permet pas de créer un ticket."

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


class DemandeLiaison(BaseModel):
    code: Annotated[str, StringConstraints(strip_whitespace=True, max_length=32)]
    canal: Literal["telegram", "discord"] = "telegram"


class CodeLiaison(BaseModel):
    code: str
    expire_le: datetime


class Liaison(BaseModel):
    cle: str
    compte: Compte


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
async def poser_question(
    demande: Question,
    utilisateur: Annotated[Utilisateur, Depends(question_limitee)],
):
    # Une référence invalide est signalée avant tout appel au modèle.
    if demande.photo_reference:
        try:
            trouver_photo(demande.photo_reference)
        except FileNotFoundError as erreur:
            raise HTTPException(status_code=404, detail=str(erreur)) from erreur
    try:
        resultat = await interroger(
            demande.question,
            demande.photo_reference,
            utilisateur=utilisateur.en_dict(),
        )
    except Exception as erreur:
        raise HTTPException(
            status_code=503, detail=message_erreur(erreur, "question")
        ) from erreur
    return reponse_api(resultat)


def reponse_api(resultat: dict) -> dict:
    """Ajoute au résultat du graphe les sources et les figures citées dans le texte."""
    figures = [
        {
            "legende": figure["legende"],
            "contenu_base64": base64.b64encode(figure["contenu"]).decode(),
            "citee": figure["citee"],
        }
        for figure in figures_reponse(resultat["reponse"])
    ]
    reserves = reserves_reponse(resultat["reponse"])
    return {
        **resultat,
        "sources": sources_reponse(resultat["reponse"]),
        "figures": figures,
        "incertitude": resultat.get("incertitude") or reserves["incertitude"],
        "clarification": resultat.get("clarification") or reserves["clarification"],
    }


def expire(brouillon: dict) -> bool:
    return datetime.fromisoformat(brouillon["expire_le"]) <= datetime.now(timezone.utc)


@app.post("/conversations/{conversation_id}/approbation", response_model=Reponse)
async def approuver(
    conversation_id: str, approbation: Approbation, utilisateur: Identite
):
    """Approuver ou annuler le brouillon affiché ; seule l'API signe le jeton."""
    if await etat_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail=BROUILLON_INTROUVABLE)
    async with VERROUS.setdefault(conversation_id, asyncio.Lock()):
        # Relu sous le verrou : un clic concurrent a pu terminer le fil entre-temps.
        etat = await etat_conversation(conversation_id)
        if etat is None:
            raise HTTPException(status_code=404, detail=BROUILLON_INTROUVABLE)
        proprietaire = (etat["utilisateur"] or {}).get("identifiant")
        if proprietaire != utilisateur.identifiant:
            raise HTTPException(status_code=403, detail=AUTRE_COMPTE)
        if not etat["en_attente"]:
            return reponse_api(etat["resultat"])
        brouillon = etat["brouillon"]
        if approbation.empreinte != brouillon["empreinte"]:
            raise HTTPException(status_code=409, detail=BROUILLON_CHANGE)
        decision = {"decision": "annuler"}
        if approbation.decision == "approuver":
            if not peut_creer_ticket(utilisateur.role):
                raise HTTPException(status_code=403, detail=ROLE_SANS_TICKET)
            if expire(brouillon):
                raise HTTPException(status_code=410, detail=BROUILLON_EXPIRE)
            try:
                jeton = jeton_approbation(
                    brouillon["id"],
                    utilisateur.identifiant,
                    brouillon["equipement"],
                    brouillon["empreinte"],
                )
            except SecretAbsent as erreur:
                raise HTTPException(status_code=503, detail=str(erreur)) from erreur
            decision = {"decision": "approuver", "jeton": jeton}
        try:
            resultat = await reprendre(conversation_id, decision)
        except Exception as erreur:
            raise HTTPException(
                status_code=503, detail=message_erreur(erreur, "question")
            ) from erreur
    return reponse_api(resultat)


def erreur_maintenance(erreur: RuntimeError) -> HTTPException:
    """Refus métier du serveur de maintenance (404, 403) ou service indisponible."""
    message = str(erreur)
    if message.startswith("Équipement inconnu"):
        return HTTPException(status_code=404, detail=message)
    if message.startswith("Accès refusé"):
        return HTTPException(status_code=403, detail=message)
    return HTTPException(status_code=503, detail=message)


@app.get("/equipements/{equipement_id}/historique", response_model=HistoriqueEquipement)
async def historique_equipement(equipement_id: str, utilisateur: Identite):
    """Historique lu avec l'identité du compte connecté : le serveur vérifie le site."""
    try:
        return await historique(utilisateur.identifiant, equipement_id)
    except RuntimeError as erreur:
        raise erreur_maintenance(erreur) from erreur


@app.get("/equipements/{equipement_id}/tickets", response_model=TicketsOuverts)
async def tickets_equipement(equipement_id: str, utilisateur: Identite):
    try:
        return await tickets_ouverts(utilisateur.identifiant, equipement_id)
    except RuntimeError as erreur:
        raise erreur_maintenance(erreur) from erreur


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
def importer_document(
    utilisateur: GestionnaireCorpus, fichier: Annotated[UploadFile, File()]
):
    return {"nom": enregistrer(fichier, {".pdf"}, "PDF").name}


@app.post("/photos", response_model=PhotoImportee, status_code=201)
def importer_photo(utilisateur: Identite, fichier: Annotated[UploadFile, File()]):
    chemin = enregistrer(fichier, uploads.EXTENSIONS_IMAGES, "PNG, JPEG et WebP")
    return {"reference": chemin.name}


@app.get("/documents", response_model=DocumentsIndexes)
def lister_documents(utilisateur: Identite):
    try:
        return {"documents": manuels_indexes(droits_lisibles(utilisateur.role))}
    except (ApiException, ValueError) as erreur:
        raise HTTPException(
            status_code=503, detail=f"Qdrant indisponible : {erreur}"
        ) from erreur


@app.post("/index", response_model=Message)
async def indexer(utilisateur: GestionnaireCorpus):
    try:
        return {"message": await indexer_manuels(utilisateur.identifiant)}
    except Exception as erreur:
        raise HTTPException(status_code=502, detail=message_erreur(erreur)) from erreur


@app.post("/liaisons/code", response_model=CodeLiaison, status_code=201)
def code_liaison(utilisateur: Identite):
    code, expire_le = liaisons.creer_code(utilisateur.identifiant)
    return {"code": code, "expire_le": expire_le}


@app.post("/liaisons", response_model=Liaison, status_code=201)
def lier_canal(demande: DemandeLiaison, requete: Request):
    """Route publique : le code à usage unique tient lieu d'authentification."""
    refuser_si_trop(LIMITE_LIAISONS, requete.client.host if requete.client else "")
    try:
        resultat = liaisons.utiliser_code(demande.code, demande.canal)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Aucun compte configuré : lancez uv run maintidoc-comptes init.",
        ) from None
    if resultat is None:
        raise HTTPException(status_code=400, detail=liaisons.CODE_INVALIDE)
    cle, compte = resultat
    return {"cle": cle, "compte": compte}


def main():
    uvicorn.run(app, host=ADRESSE.hostname or "127.0.0.1", port=ADRESSE.port or 8010)


if __name__ == "__main__":
    main()
