"""Bot Discord (discord.py) relié à l'API FastAPI, comme Streamlit (livrable L4.1).

Commandes slash de la feuille de route : /start CODE, /ask, /analyze (avec une photo en
pièce jointe), /history, /tickets, /create_ticket, /approve et /cancel, plus /help. Le bot
s'installe sur le compte Discord de l'utilisateur (« Ajouter à mes applications »), pas sur
un serveur, et ne répond qu'en message privé : une photo envoyée au bot est analysée avec
sa légende, un texte simple est une question, et les commandes peuvent aussi être tapées
(« /history IMP-CASA-01 »). Les messages de serveur sont ignorés.

La logique, commune avec Telegram, est dans maintidoc.bot.service. Liaison : dans
Streamlit, « Lier une messagerie » donne un code à usage unique ; /start CODE l'échange
contre une clé propre à Discord, gardée dans data/securite/discord.sqlite (ignoré par
git). Lancement : uv run maintidoc-discord avec DISCORD_BOT_TOKEN dans .env.
"""

import io
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

import discord
from discord import app_commands

from maintidoc import config
from maintidoc.bot.service import Liaisons, ServiceBot, Textes

LONGUEUR_DISCORD = 2000  # Discord refuse les messages de plus de 2 000 caractères.
LONGUEUR_REPONSE = 6000  # Une réponse tient en trois messages au plus.
TEXTES_DISCORD = Textes(
    aide=(
        "MAINTiDOC répond à partir des manuels et du parc de maintenance.\n"
        "/ask question — question sur la documentation\n"
        "Photo avec votre question en légende — analyse d'une photo de l'appareil "
        "(ou /analyze question photo)\n"
        "/history IMP-CASA-01 — historique d'un équipement\n"
        "/tickets IMP-CASA-01 — tickets ouverts\n"
        "/create_ticket IMP-CASA-01 description — brouillon de ticket\n"
        "/approve ou /cancel — décider du brouillon affiché\n"
        "Le système ne pilote aucun équipement et ne donne aucun diagnostic garanti."
    ),
    non_lie=(
        "Compte non lié. Dans Streamlit, cliquez sur « Lier une messagerie (Discord ou "
        "Telegram) », puis envoyez ici : /start CODE"
    ),
    liaison_perdue=(
        "La liaison de ce compte n'est plus valable. Demandez un nouveau code dans "
        "Streamlit, puis envoyez : /start CODE"
    ),
    sans_photo=(
        "Envoyez d'abord une photo de l'appareil, avec votre question en légende, ou "
        "utilisez /analyze avec l'option photo."
    ),
    photo_recue="Photo reçue. Envoyez maintenant votre question sur cette photo.",
)
NON_IMAGE = "Envoyez une photo (image) de l'appareil : les autres fichiers ne sont pas acceptés."
ERREUR = "Une erreur est survenue. Réessayez dans un instant."
PHOTO_MAX = 10 * 1024 * 1024  # Limite d'une pièce jointe Discord sans abonnement.
TROP_LOURDE = "Photo trop lourde : 10 Mo au plus."
COMMANDE_TAPEE = re.compile(r"^/(\w+)(?:@\S+)?\s*(.*)$", re.DOTALL)

journal = logging.getLogger(__name__)


def chemin_liaisons() -> Path:
    return config.DATA / "securite" / "discord.sqlite"


def decouper(texte: str, limite: int = LONGUEUR_DISCORD) -> list[str]:
    """Morceaux de `limite` caractères au plus, coupés au dernier saut de ligne possible."""
    morceaux = []
    while len(texte) > limite:
        coupure = texte.rfind("\n", 0, limite + 1)
        if coupure <= 0:
            morceaux.append(texte[:limite])
            texte = texte[limite:]
        else:
            morceaux.append(texte[:coupure])
            texte = texte[coupure + 1 :]
    if texte or not morceaux:
        morceaux.append(texte)
    return morceaux


def est_image(piece) -> bool:
    return (piece.content_type or "").startswith("image/")


def nom_photo(piece) -> str:
    return f"discord_{piece.id}{Path(piece.filename).suffix.lower() or '.jpg'}"


async def lire_photo(
    service: ServiceBot, utilisateur: int, piece
) -> tuple[bytes | None, str | None]:
    """(contenu, None), ou (None, refus) sans rien télécharger : type, taille, liaison."""
    if not est_image(piece):
        return None, NON_IMAGE
    if piece.size > PHOTO_MAX:
        return None, TROP_LOURDE
    if refus := service.refus_avant_envoi(utilisateur):
        return None, refus
    return await piece.read(), None


async def executer(
    service: ServiceBot, utilisateur: int, nom: str, argument: str
) -> str:
    """Commande de la feuille de route → méthode du service ; inconnue : l'aide."""
    actions = {
        "start": lambda: service.demarrer(utilisateur, argument),
        "ask": lambda: service.demander(utilisateur, argument),
        "analyze": lambda: service.analyser(utilisateur, argument),
        "history": lambda: service.historique(utilisateur, argument),
        "tickets": lambda: service.tickets(utilisateur, argument),
        "create_ticket": lambda: service.creer_ticket(utilisateur, argument),
        "approve": lambda: service.decider(utilisateur, "approuver"),
        "cancel": lambda: service.decider(utilisateur, "annuler"),
    }
    action = actions.get(nom.lower())
    return await action() if action else service.textes.aide


def message_figures(figures: list[dict]) -> tuple[str, list[discord.File]]:
    """Message des illustrations : légende courte (manuel, page) et images jointes."""
    legendes = [figure["legende"].split(" — ")[0] for figure in figures]
    titre = (
        "Illustration du manuel :" if len(figures) == 1 else "Illustrations du manuel :"
    )
    texte = "\n".join(
        [titre] + [f"{numero}. {legende}" for numero, legende in enumerate(legendes, 1)]
    )
    fichiers = [
        discord.File(
            io.BytesIO(figure["contenu"]),
            filename=f"figure_{numero}.png",
            description=legende,
        )
        for numero, (figure, legende) in enumerate(zip(figures, legendes), 1)
    ]
    return texte, fichiers


async def repondre(
    interaction,
    produire: Callable[[], Awaitable[str]],
    joindre: Callable[[], list[dict]] | None = None,
) -> None:
    """Accusé immédiat, puis la réponse en un ou plusieurs messages (éphémères en serveur).

    joindre donne les illustrations des pages citées, envoyées après le texte.
    """
    prive = interaction.guild is not None
    await interaction.response.defer(ephemeral=prive, thinking=True)
    try:
        texte = await produire()
    except Exception:
        # Sans ce message, Discord afficherait « réfléchit… » indéfiniment.
        journal.exception("Commande Discord en échec")
        texte = ERREUR
    for morceau in decouper(texte):
        await interaction.followup.send(morceau, ephemeral=prive)
    figures = joindre() if joindre else []
    if figures and texte != ERREUR:
        legendes, fichiers = message_figures(figures)
        await interaction.followup.send(legendes, files=fichiers, ephemeral=prive)


async def traiter_message(service: ServiceBot, message) -> list[str]:
    """Message privé → réponses à envoyer ; messages de serveur et de bots ignorés."""
    if message.author.bot or message.guild is not None:
        return []
    utilisateur = message.author.id
    contenu = message.content.strip()
    if message.attachments:
        piece = message.attachments[0]
        photo, refus = await lire_photo(service, utilisateur, piece)
        if refus:
            return [refus]
        texte = await service.recevoir_photo(
            utilisateur, nom_photo(piece), photo, contenu
        )
    elif commande := COMMANDE_TAPEE.match(contenu):
        nom, argument = commande.groups()
        texte = await executer(service, utilisateur, nom, argument)
    elif contenu:
        texte = await service.message_libre(utilisateur, contenu)
    else:
        texte = service.textes.aide
    return decouper(texte)


def creer_arbre(
    client: discord.Client, service: ServiceBot
) -> app_commands.CommandTree:
    """Commandes slash → ServiceBot, chacune par repondre()."""
    # Message privé avec le bot seulement, application installée sur le compte de
    # l'utilisateur : les réponses, photos et brouillons ne passent par aucun serveur.
    arbre = app_commands.CommandTree(
        client,
        allowed_contexts=app_commands.AppCommandContext(
            guild=False, dm_channel=True, private_channel=False
        ),
        allowed_installs=app_commands.AppInstallationType(guild=False, user=True),
    )

    def figures(interaction: discord.Interaction):
        return lambda: service.prendre_figures(interaction.user.id)

    def lancer(interaction: discord.Interaction, nom: str, argument: str = ""):
        return repondre(
            interaction,
            lambda: executer(service, interaction.user.id, nom, argument),
            figures(interaction),
        )

    @arbre.command(name="start", description="Lier votre compte MAINTiDOC")
    @app_commands.describe(code="Code à usage unique donné par Streamlit")
    async def start(interaction: discord.Interaction, code: str):
        await lancer(interaction, "start", code)

    @arbre.command(name="ask", description="Question sur la documentation")
    @app_commands.describe(question="Votre question")
    async def ask(interaction: discord.Interaction, question: str):
        await lancer(interaction, "ask", question)

    @arbre.command(name="history", description="Historique d'un équipement")
    @app_commands.describe(equipement="Identifiant, par exemple IMP-CASA-01")
    async def history(interaction: discord.Interaction, equipement: str):
        await lancer(interaction, "history", equipement)

    @arbre.command(name="tickets", description="Tickets ouverts d'un équipement")
    @app_commands.describe(equipement="Identifiant, par exemple P-101")
    async def tickets(interaction: discord.Interaction, equipement: str):
        await lancer(interaction, "tickets", equipement)

    @arbre.command(name="create_ticket", description="Préparer un brouillon de ticket")
    @app_commands.describe(
        texte="Équipement puis description, par exemple IMP-CASA-01 bourrages répétés"
    )
    async def create_ticket(interaction: discord.Interaction, texte: str):
        await lancer(interaction, "create_ticket", texte)

    @arbre.command(name="analyze", description="Analyse d'une photo de l'appareil")
    @app_commands.describe(
        question="Votre question sur la photo",
        photo="Photo de l'appareil (sinon, la dernière envoyée)",
    )
    async def analyze(
        interaction: discord.Interaction,
        question: str,
        photo: discord.Attachment | None = None,
    ):
        async def produire() -> str:
            utilisateur = interaction.user.id
            if photo is None:
                return await service.analyser(utilisateur, question)
            contenu, refus = await lire_photo(service, utilisateur, photo)
            if refus:
                return refus
            return await service.recevoir_photo(
                utilisateur, nom_photo(photo), contenu, question
            )

        await repondre(interaction, produire, figures(interaction))

    @arbre.command(name="approve", description="Approuver le brouillon affiché")
    async def approve(interaction: discord.Interaction):
        await lancer(interaction, "approve")

    @arbre.command(name="cancel", description="Annuler le brouillon affiché")
    async def cancel(interaction: discord.Interaction):
        await lancer(interaction, "cancel")

    @arbre.command(name="help", description="Commandes de MAINTiDOC")
    async def aide(interaction: discord.Interaction):
        async def produire() -> str:
            return service.textes.aide

        await repondre(interaction, produire)

    return arbre


class ClientMaintidoc(discord.Client):
    """Client sans intention privilégiée : commandes slash et messages privés."""

    def __init__(self, service: ServiceBot):
        super().__init__(intents=discord.Intents.default())
        self.service = service
        self.arbre = creer_arbre(self, service)

    async def setup_hook(self) -> None:
        # Commandes globales : seules celles-ci apparaissent en message privé.
        await self.arbre.sync()

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is not None:
            return
        try:
            async with message.channel.typing():
                reponses = await traiter_message(self.service, message)
        except Exception:
            journal.exception("Message Discord en échec")
            reponses = [ERREUR]
        for morceau in reponses:
            await message.channel.send(morceau)
        if figures := self.service.prendre_figures(message.author.id):
            legendes, fichiers = message_figures(figures)
            await message.channel.send(legendes, files=fichiers)


def main() -> None:
    jeton = config.DISCORD_BOT_TOKEN
    if not jeton:
        raise SystemExit(
            "DISCORD_BOT_TOKEN absent de .env : créez une application sur "
            "https://discord.com/developers/applications (Bot > Reset Token), copiez "
            "son jeton dans .env, puis relancez uv run maintidoc-discord."
        )
    service = ServiceBot(
        Liaisons(chemin_liaisons()),
        canal="discord",
        textes=TEXTES_DISCORD,
        longueur_max=LONGUEUR_REPONSE,
        avec_figures=True,
    )
    ClientMaintidoc(service).run(jeton)


if __name__ == "__main__":
    main()
