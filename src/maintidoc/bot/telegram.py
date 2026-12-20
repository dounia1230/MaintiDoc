"""Bot Telegram (aiogram) relié à l'API FastAPI, comme Streamlit (livrable L4.1).

Commandes : /start CODE, /ask, /analyze (avec une photo), /history, /tickets,
/create_ticket, /approve et /cancel. Le bot n'a aucun droit propre : chaque appel porte la
clé du compte lié, et l'API vérifie rôle, sites, droits documentaires et approbations.

Liaison : dans Streamlit, « Lier mon compte Telegram » donne un code à usage unique ;
/start CODE l'échange contre une clé propre à Telegram, gardée dans
data/securite/telegram.sqlite (dossier ignoré par git). Lancement : uv run maintidoc-bot
avec TELEGRAM_BOT_TOKEN dans .env.
"""

import asyncio
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.security.limites import LimiteDebit

LONGUEUR_MAX = 4000  # Telegram refuse les messages de plus de 4 096 caractères.
EQUIPEMENT = re.compile(r"\b(?:[A-Z]{3}-[A-Z]+-\d{2}|P-\d{3})\b", re.IGNORECASE)
AIDE = (
    "MAINTiDOC répond à partir des manuels et du parc de maintenance.\n"
    "/ask question — question sur la documentation\n"
    "Photo avec la légende /analyze question — analyse d'une photo de l'appareil\n"
    "/history IMP-CASA-01 — historique d'un équipement\n"
    "/tickets IMP-CASA-01 — tickets ouverts\n"
    "/create_ticket IMP-CASA-01 description — brouillon de ticket\n"
    "/approve ou /cancel — décider du brouillon affiché\n"
    "Le système ne pilote aucun équipement et ne donne aucun diagnostic garanti."
)
NON_LIE = (
    "Compte non lié. Dans Streamlit, cliquez sur « Lier mon compte Telegram », "
    "puis envoyez ici : /start CODE"
)
LIAISON_PERDUE = (
    "La liaison de ce compte n'est plus valable. Demandez un nouveau code dans "
    "Streamlit, puis envoyez : /start CODE"
)
USAGE_ASK = "Usage : /ask votre question"
USAGE_EQUIPEMENT = "Usage : /history IMP-CASA-01 ou /tickets P-101"
USAGE_TICKET = "Usage : /create_ticket IMP-CASA-01 description du problème"
SANS_PHOTO = (
    "Envoyez d'abord une photo de l'appareil, avec en légende : /analyze votre question"
)
PHOTO_RECUE = "Photo reçue. Envoyez maintenant : /analyze votre question"
SANS_BROUILLON = "Aucun brouillon de ticket en attente."


def chemin_liaisons() -> Path:
    return config.DATA / "securite" / "telegram.sqlite"


class Liaisons:
    """Clé API de chaque utilisateur Telegram lié, dans une petite base locale."""

    def __init__(self, chemin: Path):
        self.chemin = chemin

    def _ouvrir(self) -> sqlite3.Connection:
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.chemin)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS liaisons (telegram_id INTEGER PRIMARY KEY, "
            "cle TEXT NOT NULL, identifiant TEXT NOT NULL)"
        )
        return conn

    def cle(self, telegram_id: int) -> str | None:
        with closing(self._ouvrir()) as conn:
            ligne = conn.execute(
                "SELECT cle FROM liaisons WHERE telegram_id = ?", (telegram_id,)
            ).fetchone()
        return ligne[0] if ligne else None

    def enregistrer(self, telegram_id: int, cle: str, identifiant: str) -> None:
        with closing(self._ouvrir()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO liaisons VALUES (?, ?, ?)",
                (telegram_id, cle, identifiant),
            )

    def oublier(self, telegram_id: int) -> None:
        with closing(self._ouvrir()) as conn, conn:
            conn.execute("DELETE FROM liaisons WHERE telegram_id = ?", (telegram_id,))


def couper(texte: str) -> str:
    texte = texte.strip() or "Réponse vide."
    return texte if len(texte) <= LONGUEUR_MAX else texte[: LONGUEUR_MAX - 1] + "…"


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
    """Logique du bot, indépendante d'aiogram : chaque méthode renvoie le texte à envoyer."""

    def __init__(
        self, liaisons: Liaisons, api=api_client, limite: LimiteDebit | None = None
    ):
        self.liaisons = liaisons
        self.api = api
        self.limite = limite or LimiteDebit(config.LIMITE_BOT_MINUTE, 60)
        self.photos: dict[int, str] = {}
        self.brouillons: dict[int, dict] = {}

    def _trop(self, utilisateur: int) -> str | None:
        attente = self.limite.attente(str(utilisateur))
        if attente > 0:
            return f"Trop de messages : réessayez dans {int(attente) + 1} s."
        return None

    async def _appeler(
        self, utilisateur: int, fonction, *args
    ) -> tuple[dict | str | None, str | None]:
        """(résultat, None) ou (None, message d'erreur) ; NON_LIE sans liaison."""
        if refus := self._trop(utilisateur):
            return None, refus
        cle = self.liaisons.cle(utilisateur)
        if cle is None:
            return None, NON_LIE
        try:
            return await asyncio.to_thread(fonction, *args, cle=cle), None
        except self.api.ErreurAPI as erreur:
            if erreur.message == "Clé d'accès invalide.":
                self.liaisons.oublier(utilisateur)
                return None, LIAISON_PERDUE
            return None, erreur.message

    async def demarrer(self, utilisateur: int, code: str) -> str:
        if not code.strip():
            return (
                f"{AIDE}\n\n{NON_LIE}"
                if self.liaisons.cle(utilisateur) is None
                else AIDE
            )
        if refus := self._trop(utilisateur):
            return refus
        try:
            lien = await asyncio.to_thread(
                self.api.lier_compte, code.strip(), "telegram"
            )
        except self.api.ErreurAPI as erreur:
            return erreur.message
        compte = lien["compte"]
        self.liaisons.enregistrer(utilisateur, lien["cle"], compte["identifiant"])
        return (
            f"Compte lié : {compte['identifiant']} ({compte['role']}, "
            f"{', '.join(compte['sites'])}).\n\n{AIDE}"
        )

    def _resultat_question(self, utilisateur: int, resultat: dict) -> str:
        brouillon = resultat.get("brouillon")
        if resultat.get("statut") == "approbation_requise" and brouillon:
            self.brouillons[utilisateur] = {
                "conversation_id": resultat["conversation_id"],
                "empreinte": brouillon["empreinte"],
            }
            return couper(f"{resultat['reponse']}\n\n{texte_brouillon(brouillon)}")
        return couper(resultat["reponse"])

    async def _question(self, utilisateur: int, question: str, photo: str = "") -> str:
        resultat, erreur = await self._appeler(
            utilisateur, self.api.poser_question, question, photo
        )
        return erreur or self._resultat_question(utilisateur, resultat)

    async def demander(self, utilisateur: int, question: str) -> str:
        if not question.strip():
            return USAGE_ASK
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
        return await self.analyser(utilisateur, question) if question else PHOTO_RECUE

    async def analyser(self, utilisateur: int, question: str) -> str:
        if utilisateur not in self.photos:
            return SANS_PHOTO
        if not question.strip():
            return PHOTO_RECUE
        return await self._question(
            utilisateur, question.strip(), self.photos[utilisateur]
        )

    async def historique(self, utilisateur: int, equipement: str) -> str:
        if not equipement.strip():
            return USAGE_EQUIPEMENT
        resultat, erreur = await self._appeler(
            utilisateur, self.api.historique_equipement, equipement.strip().upper()
        )
        return erreur or couper(texte_historique(resultat))

    async def tickets(self, utilisateur: int, equipement: str) -> str:
        if not equipement.strip():
            return USAGE_EQUIPEMENT
        resultat, erreur = await self._appeler(
            utilisateur, self.api.tickets_ouverts, equipement.strip().upper()
        )
        return erreur or couper(texte_tickets(resultat))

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
        return couper(resultat["reponse"])


async def telecharger_photo(robot: Bot, identifiant: str) -> bytes:
    flux = await robot.download(identifiant)
    return flux.getvalue()


def creer_routeur(service: ServiceBot, telecharger=telecharger_photo) -> Router:
    """Commandes Telegram → ServiceBot ; chaque gestionnaire renvoie la réponse à envoyer."""
    routeur = Router()

    def arguments(commande: CommandObject) -> str:
        return commande.args or ""

    # Avant les commandes : leur filtre lit aussi la légende d'une photo.
    @routeur.message(F.photo)
    async def photo(message: Message, bot: Bot):
        # Telegram propose plusieurs tailles : la dernière est la plus grande.
        fichier = message.photo[-1]
        contenu = await telecharger(bot, fichier.file_id)
        return message.answer(
            await service.recevoir_photo(
                message.from_user.id,
                f"telegram_{fichier.file_unique_id}.jpg",
                contenu,
                message.caption or "",
            )
        )

    @routeur.message(CommandStart())
    async def start(message: Message, command: CommandObject):
        return message.answer(
            await service.demarrer(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("ask"))
    async def ask(message: Message, command: CommandObject):
        return message.answer(
            await service.demander(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("analyze"))
    async def analyze(message: Message, command: CommandObject):
        return message.answer(
            await service.analyser(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("history"))
    async def history(message: Message, command: CommandObject):
        return message.answer(
            await service.historique(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("tickets"))
    async def tickets(message: Message, command: CommandObject):
        return message.answer(
            await service.tickets(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("create_ticket"))
    async def create_ticket(message: Message, command: CommandObject):
        return message.answer(
            await service.creer_ticket(message.from_user.id, arguments(command))
        )

    @routeur.message(Command("approve"))
    async def approve(message: Message):
        return message.answer(await service.decider(message.from_user.id, "approuver"))

    @routeur.message(Command("cancel"))
    async def cancel(message: Message):
        return message.answer(await service.decider(message.from_user.id, "annuler"))

    @routeur.message()
    async def autre(message: Message):
        return message.answer(AIDE)

    return routeur


def main() -> None:
    jeton = config.TELEGRAM_BOT_TOKEN
    if not jeton:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN absent de .env : créez un bot avec @BotFather, "
            "copiez son jeton dans .env, puis relancez uv run maintidoc-bot."
        )
    service = ServiceBot(Liaisons(chemin_liaisons()))
    distributeur = Dispatcher()
    distributeur.include_router(creer_routeur(service))
    asyncio.run(distributeur.start_polling(Bot(jeton)))


if __name__ == "__main__":
    main()
