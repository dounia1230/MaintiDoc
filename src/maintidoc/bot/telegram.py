"""Bot Telegram (aiogram) relié à l'API FastAPI, comme Streamlit (livrable L4.1).

Commandes : /start CODE, /ask, /analyze (avec une photo), /history, /tickets,
/create_ticket, /approve et /cancel. La logique, commune avec Discord, est dans
maintidoc.bot.service ; ce module ne fait que relier les messages aiogram à ServiceBot.

Liaison : dans Streamlit, « Lier une messagerie » donne un code à usage unique ;
/start CODE l'échange contre une clé propre à Telegram, gardée dans
data/securite/telegram.sqlite (dossier ignoré par git). Lancement : uv run maintidoc-bot
avec TELEGRAM_BOT_TOKEN dans .env.
"""

import asyncio
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.bot import service
from maintidoc.bot.service import (  # noqa: F401 (noms réexportés)
    EQUIPEMENT,
    LONGUEUR_MAX,
    SANS_BROUILLON,
    USAGE_ASK,
    USAGE_EQUIPEMENT,
    USAGE_TICKET,
    Liaisons,
    Textes,
    couper,
    heure_utc,
    texte_brouillon,
    texte_historique,
    texte_tickets,
)
from maintidoc.security.limites import LimiteDebit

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
    "Compte non lié. Dans Streamlit, cliquez sur « Lier une messagerie (Discord ou "
    "Telegram) », puis envoyez ici : /start CODE"
)
LIAISON_PERDUE = (
    "La liaison de ce compte n'est plus valable. Demandez un nouveau code dans "
    "Streamlit, puis envoyez : /start CODE"
)
SANS_PHOTO = (
    "Envoyez d'abord une photo de l'appareil, avec en légende : /analyze votre question"
)
PHOTO_RECUE = "Photo reçue. Envoyez maintenant : /analyze votre question"
TEXTES_TELEGRAM = Textes(
    aide=AIDE,
    non_lie=NON_LIE,
    liaison_perdue=LIAISON_PERDUE,
    sans_photo=SANS_PHOTO,
    photo_recue=PHOTO_RECUE,
)


def chemin_liaisons() -> Path:
    return config.DATA / "securite" / "telegram.sqlite"


class ServiceBot(service.ServiceBot):
    """ServiceBot sur le canal Telegram, avec ses textes et sa longueur maximale."""

    def __init__(
        self, liaisons: Liaisons, api=api_client, limite: LimiteDebit | None = None
    ):
        super().__init__(
            liaisons, canal="telegram", textes=TEXTES_TELEGRAM, api=api, limite=limite
        )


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
