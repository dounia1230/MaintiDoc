"""Bot Discord sans réseau : interactions, messages et pièces jointes simulés."""

import asyncio
from types import SimpleNamespace

import discord
import pytest

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.bot import discord_bot
from maintidoc.bot.service import Liaisons, ServiceBot
from maintidoc.security.limites import LimiteDebit

COMPTE = {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]}
REPONSE = "Nettoyez la tête (manuel.pdf, page 4)."
ALICE = 101


class FausseReponse:
    def __init__(self, notes):
        self.notes = notes

    async def defer(self, **options):
        self.notes.append(("defer", options))


class FausseSuite:
    def __init__(self, notes):
        self.notes = notes

    async def send(self, contenu, **options):
        self.notes.append(("send", contenu, options))


def interaction(serveur: bool):
    notes = []
    return SimpleNamespace(
        guild=SimpleNamespace(id=9) if serveur else None,
        user=SimpleNamespace(id=ALICE),
        response=FausseReponse(notes),
        followup=FausseSuite(notes),
        notes=notes,
    )


class FaussePiece:
    def __init__(
        self, identifiant=55, nom="photo.jpg", type_contenu="image/jpeg", taille=3
    ):
        self.id = identifiant
        self.filename = nom
        self.content_type = type_contenu
        self.size = taille
        self.lue = False

    async def read(self):
        self.lue = True
        return b"img"


def message(contenu="", pieces=(), serveur=False, robot=False):
    return SimpleNamespace(
        content=contenu,
        attachments=list(pieces),
        guild=SimpleNamespace(id=9) if serveur else None,
        author=SimpleNamespace(id=ALICE, bot=robot),
    )


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    appels = []

    def noter(nom, resultat):
        def appel(*args, **kwargs):
            appels.append((nom, args, kwargs))
            return resultat

        return appel

    api = SimpleNamespace(
        ErreurAPI=api_client.ErreurAPI,
        lier_compte=noter("lier_compte", {"cle": "cle-dc", "compte": COMPTE}),
        poser_question=noter("poser_question", {"reponse": REPONSE}),
        importer_photo=noter("importer_photo", "photo_abc.jpg"),
    )
    bot = ServiceBot(
        Liaisons(discord_bot.chemin_liaisons()),
        canal="discord",
        textes=discord_bot.TEXTES_DISCORD,
        api=api,
        limite=LimiteDebit(100, 60),
        longueur_max=discord_bot.LONGUEUR_REPONSE,
    )
    bot.liaisons.enregistrer(ALICE, "cle-dc", "tech.casa")
    bot.appels = appels
    return bot


def noms(service):
    return [nom for nom, _, _ in service.appels]


def test_decouper_au_saut_de_ligne():
    texte = "a" * 1500 + "\n" + "b" * 1000
    assert discord_bot.decouper(texte) == ["a" * 1500, "b" * 1000]


def test_decouper_ligne_trop_longue():
    texte = "x" * 4500
    morceaux = discord_bot.decouper(texte)
    assert [len(m) for m in morceaux] == [2000, 2000, 500]
    assert "".join(morceaux) == texte


def test_decouper_texte_court():
    assert discord_bot.decouper("Bonjour") == ["Bonjour"]


async def produire(texte):
    return texte


def test_commande_en_serveur_est_ephemere():
    inter = interaction(serveur=True)
    asyncio.run(discord_bot.repondre(inter, lambda: produire("ok")))
    assert inter.notes == [
        ("defer", {"ephemeral": True, "thinking": True}),
        ("send", "ok", {"ephemeral": True}),
    ]


def test_commande_en_prive_n_est_pas_ephemere():
    inter = interaction(serveur=False)
    asyncio.run(discord_bot.repondre(inter, lambda: produire("ok")))
    assert inter.notes == [
        ("defer", {"ephemeral": False, "thinking": True}),
        ("send", "ok", {"ephemeral": False}),
    ]


def test_reponse_longue_envoyee_en_plusieurs_messages():
    inter = interaction(serveur=False)
    asyncio.run(discord_bot.repondre(inter, lambda: produire("y" * 4500)))
    envois = [note for note in inter.notes if note[0] == "send"]
    assert [len(contenu) for _, contenu, _ in envois] == [2000, 2000, 500]


def test_erreur_inattendue_envoie_un_message():
    async def echec():
        raise RuntimeError("API arrêtée")

    inter = interaction(serveur=True)
    asyncio.run(discord_bot.repondre(inter, echec))
    assert inter.notes[-1] == ("send", discord_bot.ERREUR, {"ephemeral": True})


def test_photo_privee_avec_legende_est_analysee(service):
    piece = FaussePiece(55, "IMG_0001.JPG")
    reponses = asyncio.run(
        discord_bot.traiter_message(service, message("Quel voyant ?", [piece]))
    )
    assert reponses == [REPONSE]
    assert service.appels[0] == (
        "importer_photo",
        ("discord_55.jpg", b"img"),
        {"cle": "cle-dc"},
    )
    assert service.appels[1] == (
        "poser_question",
        ("Quel voyant ?", "photo_abc.jpg"),
        {"cle": "cle-dc"},
    )


def test_photo_privee_sans_legende_attend_la_question(service):
    reponses = asyncio.run(
        discord_bot.traiter_message(service, message("", [FaussePiece()]))
    )
    assert reponses == [discord_bot.TEXTES_DISCORD.photo_recue]
    assert noms(service) == ["importer_photo"]


def test_texte_prive_est_une_question(service):
    reponses = asyncio.run(
        discord_bot.traiter_message(service, message("Comment nettoyer la tête ?"))
    )
    assert reponses == [REPONSE]
    assert service.appels == [
        ("poser_question", ("Comment nettoyer la tête ?", ""), {"cle": "cle-dc"})
    ]


def test_piece_jointe_non_image_refusee_en_prive(service):
    pdf = FaussePiece(56, "manuel.pdf", "application/pdf")
    reponses = asyncio.run(
        discord_bot.traiter_message(service, message("Lis ceci", [pdf]))
    )
    assert reponses == [discord_bot.NON_IMAGE]
    assert service.appels == []


def test_messages_ignores(service):
    for ignore in (
        message("Bonjour", robot=True),
        message("Bonjour", serveur=True),
        message("", [FaussePiece()], serveur=True),
    ):
        assert asyncio.run(discord_bot.traiter_message(service, ignore)) == []
    assert service.appels == []


def test_message_prive_vide_donne_l_aide(service):
    reponses = asyncio.run(discord_bot.traiter_message(service, message("  ")))
    assert reponses == [discord_bot.TEXTES_DISCORD.aide]


def test_liaison_par_start_sur_le_canal_discord(service):
    service.liaisons.oublier(ALICE)
    texte = asyncio.run(service.demarrer(ALICE, "ABCD2345"))
    assert texte.startswith("Compte lié : tech.casa")
    assert service.appels == [("lier_compte", ("ABCD2345", "discord"), {})]


@pytest.fixture
def arbre(service):
    client = discord.Client(intents=discord.Intents.default())
    return discord_bot.creer_arbre(client, service)


def commande(arbre, nom):
    return next(c for c in arbre.get_commands() if c.name == nom)


def test_arbre_declare_les_commandes_de_la_feuille_de_route(arbre):
    assert {c.name for c in arbre.get_commands()} == {
        "start",
        "ask",
        "analyze",
        "history",
        "tickets",
        "create_ticket",
        "approve",
        "cancel",
        "help",
    }


def test_analyze_avec_photo_importe_puis_analyse(arbre, service):
    inter = interaction(serveur=True)
    asyncio.run(
        commande(arbre, "analyze").callback(
            inter, question="Quel voyant ?", photo=FaussePiece(57)
        )
    )
    assert noms(service) == ["importer_photo", "poser_question"]
    assert inter.notes[-1] == ("send", REPONSE, {"ephemeral": True})


def test_analyze_refuse_une_piece_jointe_non_image(arbre, service):
    inter = interaction(serveur=False)
    pdf = FaussePiece(58, "manuel.pdf", "application/pdf")
    asyncio.run(commande(arbre, "analyze").callback(inter, question="?", photo=pdf))
    assert service.appels == []
    assert inter.notes[-1] == ("send", discord_bot.NON_IMAGE, {"ephemeral": False})


def test_analyze_sans_photo_utilise_la_derniere(arbre, service):
    inter = interaction(serveur=False)
    asyncio.run(commande(arbre, "analyze").callback(inter, question="Quel voyant ?"))
    assert inter.notes[-1][1] == discord_bot.TEXTES_DISCORD.sans_photo


def test_ask_passe_par_le_service(arbre, service):
    inter = interaction(serveur=True)
    asyncio.run(commande(arbre, "ask").callback(inter, question="Bourrage papier ?"))
    assert service.appels == [
        ("poser_question", ("Bourrage papier ?", ""), {"cle": "cle-dc"})
    ]
    assert inter.notes[-1] == ("send", REPONSE, {"ephemeral": True})


def test_main_sans_jeton_explique(monkeypatch):
    monkeypatch.setattr(config, "DISCORD_BOT_TOKEN", "")
    with pytest.raises(SystemExit, match="DISCORD_BOT_TOKEN"):
        discord_bot.main()


def test_photo_sans_legende_puis_texte_analyse_la_photo(service):
    asyncio.run(discord_bot.traiter_message(service, message("", [FaussePiece()])))
    asyncio.run(discord_bot.traiter_message(service, message("Quel voyant ?")))
    asyncio.run(discord_bot.traiter_message(service, message("Et le bac ?")))
    questions = [args for nom, args, _ in service.appels if nom == "poser_question"]
    # La question qui suit la photo porte sur elle ; la suivante redevient une question
    # documentaire simple.
    assert questions == [("Quel voyant ?", "photo_abc.jpg"), ("Et le bac ?", "")]


def test_commandes_tapees_en_prive(service):
    service.liaisons.oublier(ALICE)
    assert asyncio.run(
        discord_bot.traiter_message(service, message("/start abcd-2345"))
    )[0].startswith("Compte lié : tech.casa")
    assert asyncio.run(discord_bot.traiter_message(service, message("/approve"))) == [
        "Aucun brouillon de ticket en attente."
    ]
    assert asyncio.run(discord_bot.traiter_message(service, message("/help"))) == [
        discord_bot.TEXTES_DISCORD.aide
    ]
    assert service.appels == [("lier_compte", ("abcd-2345", "discord"), {})]


def test_photo_d_un_compte_non_lie_n_est_pas_telechargee(service):
    service.liaisons.oublier(ALICE)
    piece = FaussePiece()
    reponses = asyncio.run(discord_bot.traiter_message(service, message("?", [piece])))
    assert reponses == [discord_bot.TEXTES_DISCORD.non_lie]
    assert not piece.lue and service.appels == []


def test_photo_trop_lourde_refusee_sans_telechargement(service, arbre):
    lourde = FaussePiece(taille=discord_bot.PHOTO_MAX + 1)
    reponses = asyncio.run(discord_bot.traiter_message(service, message("?", [lourde])))
    assert reponses == [discord_bot.TROP_LOURDE]
    inter = interaction(serveur=True)
    asyncio.run(commande(arbre, "analyze").callback(inter, question="?", photo=lourde))
    assert inter.notes[-1] == ("send", discord_bot.TROP_LOURDE, {"ephemeral": True})
    assert not lourde.lue and service.appels == []


def test_ask_apres_une_photo_sans_legende_oublie_la_photo(service):
    asyncio.run(discord_bot.traiter_message(service, message("", [FaussePiece()])))
    asyncio.run(discord_bot.traiter_message(service, message("/ask Bourrage ?")))
    asyncio.run(discord_bot.traiter_message(service, message("Et le bac ?")))
    questions = [args for nom, args, _ in service.appels if nom == "poser_question"]
    assert questions == [("Bourrage ?", ""), ("Et le bac ?", "")]


def test_question_refusee_garde_la_photo_en_attente(service):
    asyncio.run(discord_bot.traiter_message(service, message("", [FaussePiece()])))
    limite = service.limite
    service.limite = LimiteDebit(1, 60)
    service.limite.attente(str(ALICE))  # quota de la minute épuisé
    refus = asyncio.run(discord_bot.traiter_message(service, message("Quel voyant ?")))
    assert refus[0].startswith("Trop de messages")
    service.limite = limite
    asyncio.run(discord_bot.traiter_message(service, message("Quel voyant ?")))
    questions = [args for nom, args, _ in service.appels if nom == "poser_question"]
    assert questions == [("Quel voyant ?", "photo_abc.jpg")]


def test_commandes_seulement_en_message_prive_et_installees_sur_le_compte(arbre):
    for commande_slash in arbre.get_commands():
        description = commande_slash.to_dict(arbre)
        # 1 = BOT_DM (message privé avec le bot) ; 1 = USER_INSTALL (compte utilisateur).
        assert description["contexts"] == [1], commande_slash.name
        assert description["integration_types"] == [1], commande_slash.name


def test_demarrage_publie_les_commandes_partout(service, monkeypatch):
    # Un ancien DISCORD_GUILD_ID dans .env ne limite plus la publication à un serveur.
    monkeypatch.setattr(config, "DISCORD_GUILD_ID", "123", raising=False)
    client = discord_bot.ClientMaintidoc(service)
    publications = []

    async def publier(**options):
        publications.append(options)

    monkeypatch.setattr(client.arbre, "sync", publier)
    asyncio.run(client.setup_hook())
    assert publications == [{}]


FIGURE = {
    "legende": "manuel.pdf, page 4 — figure : processed/figures/tete.png",
    "contenu": b"\x89PNG-tete",
    "citee": True,
}


def avec_figure(service, figures=(FIGURE,)):
    service.avec_figures = True
    service.api.poser_question = lambda question, photo="", *, cle: {
        "reponse": REPONSE,
        "figures": list(figures),
    }


def test_message_figures_legende_courte_et_fichiers():
    texte, fichiers = discord_bot.message_figures([FIGURE])
    assert texte == "Illustration du manuel :\n1. manuel.pdf, page 4"
    (fichier,) = fichiers
    assert fichier.filename == "figure_1.png"
    assert fichier.description == "manuel.pdf, page 4"
    assert fichier.fp.read() == b"\x89PNG-tete"


def test_ask_envoie_la_figure_citee_apres_le_texte(arbre, service):
    avec_figure(service)
    inter = interaction(serveur=False)
    asyncio.run(commande(arbre, "ask").callback(inter, question="Tête ?"))
    envois = [note for note in inter.notes if note[0] == "send"]
    assert [contenu for _, contenu, _ in envois] == [
        REPONSE,
        "Illustration du manuel :\n1. manuel.pdf, page 4",
    ]
    (fichier,) = envois[1][2]["files"]
    assert fichier.filename == "figure_1.png"
    assert service.prendre_figures(ALICE) == []


def test_ask_sans_figure_citee_n_envoie_que_le_texte(arbre, service):
    avec_figure(service, figures=[{**FIGURE, "citee": False}])
    inter = interaction(serveur=False)
    asyncio.run(commande(arbre, "ask").callback(inter, question="Tête ?"))
    assert [note for note in inter.notes if note[0] == "send"] == [
        ("send", REPONSE, {"ephemeral": False})
    ]


class FauxSalon:
    def __init__(self):
        self.envois = []

    def typing(self):
        class Saisie:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *erreur):
                return False

        return Saisie()

    async def send(self, contenu, **options):
        self.envois.append((contenu, options))


def test_message_prive_envoie_la_figure_citee_apres_le_texte(service):
    avec_figure(service)
    client = discord_bot.ClientMaintidoc(service)
    salon = FauxSalon()
    prive = message("Comment nettoyer la tête ?")
    prive.channel = salon
    asyncio.run(client.on_message(prive))
    assert [contenu for contenu, _ in salon.envois] == [
        REPONSE,
        "Illustration du manuel :\n1. manuel.pdf, page 4",
    ]
    assert len(salon.envois[1][1]["files"]) == 1


def test_main_active_les_figures(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "DISCORD_BOT_TOKEN", "jeton")
    services = []
    monkeypatch.setattr(
        discord_bot.ClientMaintidoc,
        "run",
        lambda client, jeton: services.append(client.service),
    )
    discord_bot.main()
    assert services[0].avec_figures is True
