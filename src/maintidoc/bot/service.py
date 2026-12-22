"""Logique commune des bots de messagerie (Telegram, Discord), reliée à l'API FastAPI.

Le bot n'a aucun droit propre : chaque appel porte la clé du compte lié au canal, et l'API
vérifie rôle, sites, droits documentaires et approbations. Chaque adaptateur (aiogram,
discord.py) ne fait que traduire ses messages en appels à ServiceBot et envoyer le texte
renvoyé.
"""

import asyncio
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.security.limites import LimiteDebit

LONGUEUR_MAX = 4000  # Telegram refuse les messages de plus de 4 096 caractères.
EQUIPEMENT = re.compile(r"\b(?:[A-Z]{3}-[A-Z]+-\d{2}|P-\d{3})\b", re.IGNORECASE)
USAGE_ASK = "Usage : /ask votre question"
USAGE_EQUIPEMENT = "Usage : /history IMP-CASA-01 ou /tickets P-101"
USAGE_TICKET = "Usage : /create_ticket IMP-CASA-01 description du problème"
SANS_BROUILLON = "Aucun brouillon de ticket en attente."


@dataclass(frozen=True)
class Textes:
    """Textes qui dépendent du canal : aide, liaison et marche à suivre pour les photos."""

    aide: str
    non_lie: str
    liaison_perdue: str
    sans_photo: str
    photo_recue: str


class Liaisons:
    """Clé API de chaque utilisateur lié sur un canal, dans une petite base locale."""

    def __init__(self, chemin: Path):
        self.chemin = chemin

    def _ouvrir(self) -> sqlite3.Connection:
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.chemin)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS liaisons (utilisateur_id INTEGER PRIMARY KEY, "
            "cle TEXT NOT NULL, identifiant TEXT NOT NULL)"
        )
        colonnes = {ligne[1] for ligne in conn.execute("PRAGMA table_info(liaisons)")}
        if "telegram_id" in colonnes:
            # Base Telegram créée avant le service commun : même table, colonne renommée.
            with conn:
                conn.execute(
                    "ALTER TABLE liaisons RENAME COLUMN telegram_id TO utilisateur_id"
                )
        return conn

    def cle(self, utilisateur: int) -> str | None:
        with closing(self._ouvrir()) as conn:
            ligne = conn.execute(
                "SELECT cle FROM liaisons WHERE utilisateur_id = ?", (utilisateur,)
            ).fetchone()
        return ligne[0] if ligne else None

    def enregistrer(self, utilisateur: int, cle: str, identifiant: str) -> None:
        with closing(self._ouvrir()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO liaisons VALUES (?, ?, ?)",
                (utilisateur, cle, identifiant),
            )

    def oublier(self, utilisateur: int) -> None:
        with closing(self._ouvrir()) as conn, conn:
            conn.execute(
                "DELETE FROM liaisons WHERE utilisateur_id = ?", (utilisateur,)
            )


def couper(texte: str, longueur_max: int = LONGUEUR_MAX) -> str:
    texte = texte.strip() or "Réponse vide."
    return texte if len(texte) <= longueur_max else texte[: longueur_max - 1] + "…"


def heure_utc(instant: str) -> str:
    return datetime.fromisoformat(instant).strftime("%H:%M UTC")


def texte_brouillon(brouillon: dict) -> str:
    # Contenu exact soumis à l'approbation : rien n'est reformulé.
    return (
        f"Brouillon de ticket — {brouillon['equipement']}\n"
        f"Titre : {brouillon['titre']}\n"
        f"Description : {brouillon['description']}\n"
        f"Expire à {heure_utc(brouillon['expire_le'])}. "
        "Répondez /approve pour créer ce ticket ou /cancel pour l'abandonner."
    )


def texte_historique(historique: dict) -> str:
    fiche = historique["equipement"]
    lignes = [
        f"{fiche['id']} — {fiche['modele']}, site {fiche['site']}",
        "Interventions :",
    ]
    lignes += [
        f"- {i['date']} · {i['type']} · {i['resume']} ({i['intervenant']})"
        for i in historique["interventions"]
    ] or ["- aucune intervention enregistrée"]
    return "\n".join(lignes)


def texte_tickets(ouverts: dict) -> str:
    if not ouverts["tickets"]:
        return f"Aucun ticket ouvert pour {ouverts['equipement']}."
    lignes = [f"Tickets ouverts — {ouverts['equipement']} :"]
    lignes += [
        f"- {t['id']} ({t['cree_le'][:10]}) : {t['titre']}" for t in ouverts["tickets"]
    ]
    return "\n".join(lignes)


class ServiceBot:
    """Logique du bot, indépendante du canal : chaque méthode renvoie le texte à envoyer."""

    def __init__(
        self,
        liaisons: Liaisons,
        *,
        canal: str,
        textes: Textes,
        api=api_client,
        limite: LimiteDebit | None = None,
        longueur_max: int = LONGUEUR_MAX,
        avec_figures: bool = False,
    ):
        self.liaisons = liaisons
        self.api = api
        self.limite = limite or LimiteDebit(config.LIMITE_BOT_MINUTE, 60)
        self.canal = canal
        self.textes = textes
        self.longueur_max = longueur_max
        self.photos: dict[int, str] = {}
        self.brouillons: dict[int, dict] = {}
        # Photo reçue sans légende : le prochain message libre porte sur elle.
        self.question_attendue: set[int] = set()
        # Illustrations des pages citées par la dernière réponse, que le canal envoie
        # après le texte (prendre_figures) ; seulement pour un canal qui les affiche.
        self.avec_figures = avec_figures
        self.figures: dict[int, list[dict]] = {}

    def _couper(self, texte: str) -> str:
        return couper(texte, self.longueur_max)

    def _trop(self, utilisateur: int) -> str | None:
        attente = self.limite.attente(str(utilisateur))
        if attente > 0:
            return f"Trop de messages : réessayez dans {int(attente) + 1} s."
        return None

    async def _appeler(
        self, utilisateur: int, fonction, *args
    ) -> tuple[dict | str | None, str | None]:
        """(résultat, None) ou (None, message d'erreur) ; texte non_lie sans liaison."""
        if refus := self._trop(utilisateur):
            return None, refus
        cle = self.liaisons.cle(utilisateur)
        if cle is None:
            return None, self.textes.non_lie
        try:
            return await asyncio.to_thread(fonction, *args, cle=cle), None
        except self.api.ErreurAPI as erreur:
            if erreur.message == "Clé d'accès invalide.":
                self.liaisons.oublier(utilisateur)
                return None, self.textes.liaison_perdue
            return None, erreur.message

    def refus_avant_envoi(self, utilisateur: int) -> str | None:
        """Refus à donner avant de télécharger une photo : compte non lié."""
        return None if self.liaisons.cle(utilisateur) else self.textes.non_lie

    async def demarrer(self, utilisateur: int, code: str) -> str:
        aide = self.textes.aide
        if not code.strip():
            return (
                f"{aide}\n\n{self.textes.non_lie}"
                if self.liaisons.cle(utilisateur) is None
                else aide
            )
        if refus := self._trop(utilisateur):
            return refus
        try:
            lien = await asyncio.to_thread(
                self.api.lier_compte, code.strip(), self.canal
            )
        except self.api.ErreurAPI as erreur:
            return erreur.message
        compte = lien["compte"]
        self.liaisons.enregistrer(utilisateur, lien["cle"], compte["identifiant"])
        return (
            f"Compte lié : {compte['identifiant']} ({compte['role']}, "
            f"{', '.join(compte['sites'])}).\n\n{aide}"
        )

    def prendre_figures(self, utilisateur: int) -> list[dict]:
        """Illustrations de la dernière réponse, remises une seule fois."""
        return self.figures.pop(utilisateur, [])

    def _resultat_question(self, utilisateur: int, resultat: dict) -> str:
        if self.avec_figures:
            # Une figure d'une page seulement consultée n'illustre pas la réponse.
            self.figures[utilisateur] = [
                figure for figure in resultat.get("figures", []) if figure.get("citee")
            ]
        brouillon = resultat.get("brouillon")
        if resultat.get("statut") == "approbation_requise" and brouillon:
            self.brouillons[utilisateur] = {
                "conversation_id": resultat["conversation_id"],
                "empreinte": brouillon["empreinte"],
            }
            return self._couper(
                f"{resultat['reponse']}\n\n{texte_brouillon(brouillon)}"
            )
        return self._couper(resultat["reponse"])

    async def _question(self, utilisateur: int, question: str, photo: str = "") -> str:
        resultat, erreur = await self._appeler(
            utilisateur, self.api.poser_question, question, photo
        )
        return erreur or self._resultat_question(utilisateur, resultat)

    async def demander(self, utilisateur: int, question: str) -> str:
        if not question.strip():
            return USAGE_ASK
        # Une question explicite sans photo : la photo en attente ne la concerne plus.
        self.question_attendue.discard(utilisateur)
        return await self._question(utilisateur, question.strip())

    async def recevoir_photo(
        self, utilisateur: int, nom: str, contenu: bytes, legende: str
    ) -> str:
        reference, erreur = await self._appeler(
            utilisateur, self.api.importer_photo, nom, contenu
        )
        if erreur:
            return erreur
        self.photos[utilisateur] = reference
        question = re.sub(r"^/analyze(@\w+)?", "", legende.strip()).strip()
        if not question:
            self.question_attendue.add(utilisateur)
            return self.textes.photo_recue
        return await self.analyser(utilisateur, question)

    async def analyser(self, utilisateur: int, question: str) -> str:
        if utilisateur not in self.photos:
            return self.textes.sans_photo
        if not question.strip():
            return self.textes.photo_recue
        resultat, erreur = await self._appeler(
            utilisateur,
            self.api.poser_question,
            question.strip(),
            self.photos[utilisateur],
        )
        if erreur:
            # Question refusée (débit, API) : la photo attend toujours sa question.
            return erreur
        self.question_attendue.discard(utilisateur)
        return self._resultat_question(utilisateur, resultat)

    async def message_libre(self, utilisateur: int, texte: str) -> str:
        """Texte sans commande : question sur la photo qui l'attend, sinon question simple."""
        if utilisateur in self.question_attendue:
            return await self.analyser(utilisateur, texte)
        return await self.demander(utilisateur, texte)

    async def historique(self, utilisateur: int, equipement: str) -> str:
        if not equipement.strip():
            return USAGE_EQUIPEMENT
        resultat, erreur = await self._appeler(
            utilisateur, self.api.historique_equipement, equipement.strip().upper()
        )
        return erreur or self._couper(texte_historique(resultat))

    async def tickets(self, utilisateur: int, equipement: str) -> str:
        if not equipement.strip():
            return USAGE_EQUIPEMENT
        resultat, erreur = await self._appeler(
            utilisateur, self.api.tickets_ouverts, equipement.strip().upper()
        )
        return erreur or self._couper(texte_tickets(resultat))

    async def creer_ticket(self, utilisateur: int, texte: str) -> str:
        if not EQUIPEMENT.search(texte):
            return USAGE_TICKET
        return await self._question(
            utilisateur, f"Créer un ticket pour {texte.strip()}"
        )

    async def decider(self, utilisateur: int, decision: str) -> str:
        """decision : « approuver » ou « annuler » le brouillon affiché à ce compte."""
        attente = self.brouillons.get(utilisateur)
        if attente is None:
            return SANS_BROUILLON
        resultat, erreur = await self._appeler(
            utilisateur,
            self.api.approuver,
            attente["conversation_id"],
            decision,
            attente["empreinte"],
        )
        if decision == "annuler":
            # Annuler abandonne le brouillon ici, même si l'API l'a déjà oublié.
            self.brouillons.pop(utilisateur, None)
        if erreur:
            return erreur
        if resultat.get("statut") != "terminee":
            return resultat.get("erreur") or "La création du ticket a échoué."
        self.brouillons.pop(utilisateur, None)
        return self._couper(resultat["reponse"])
