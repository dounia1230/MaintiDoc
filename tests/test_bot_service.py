"""Service commun des bots de messagerie : canal, textes et longueur propres à chacun."""

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from maintidoc.api import client as api_client
from maintidoc.bot import service as bot_service
from maintidoc.bot import telegram
from maintidoc.bot.service import Liaisons, ServiceBot, Textes
from maintidoc.security.limites import LimiteDebit

COMPTE = {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]}
TEXTES = Textes(
    aide="Aide du canal",
    non_lie="Liez votre compte avec /start CODE",
    liaison_perdue="Liaison perdue",
    sans_photo="Envoyez une photo",
    photo_recue="Photo reçue, posez votre question",
)


@pytest.fixture
def service(tmp_path):
    appels = []
    api = SimpleNamespace(
        ErreurAPI=api_client.ErreurAPI,
        lier_compte=lambda code, canal: (
            appels.append(canal) or {"cle": "cle-dc", "compte": COMPTE}
        ),
        poser_question=lambda question, photo="", *, cle: {"reponse": "x" * 3000},
        importer_photo=lambda nom, contenu, *, cle: "photo.jpg",
    )
    bot = ServiceBot(
        Liaisons(tmp_path / "discord.sqlite"),
        api=api,
        limite=LimiteDebit(100, 60),
        canal="discord",
        textes=TEXTES,
        longueur_max=2500,
    )
    bot.appels = appels
    return bot


def test_service_discord_lie_sur_le_canal_discord(service):
    texte = asyncio.run(service.demarrer(7, "ABCD2345"))
    assert service.appels == ["discord"]
    assert texte.startswith("Compte lié : tech.casa (technicien, CASA).")
    assert "Aide du canal" in texte
    assert service.liaisons.cle(7) == "cle-dc"


def test_textes_du_canal_utilises(service):
    assert asyncio.run(service.demander(7, "Comment nettoyer ?")) == TEXTES.non_lie
    asyncio.run(service.demarrer(7, "ABCD2345"))
    photo = asyncio.run(service.recevoir_photo(7, "p.jpg", b"img", ""))
    assert photo == TEXTES.photo_recue


def test_longueur_max_du_canal(service):
    asyncio.run(service.demarrer(7, "ABCD2345"))
    reponse = asyncio.run(service.demander(7, "question"))
    assert len(reponse) == 2500 and reponse.endswith("…")


def test_liaisons_utilisateurs_distincts(tmp_path):
    liaisons = Liaisons(tmp_path / "l.sqlite")
    liaisons.enregistrer(1, "a", "tech.casa")
    liaisons.enregistrer(2, "b", "chef.casa")
    liaisons.oublier(1)
    assert (liaisons.cle(1), liaisons.cle(2)) == (None, "b")


def test_telegram_garde_ses_textes_et_son_canal():
    assert issubclass(telegram.ServiceBot, ServiceBot)
    assert telegram.ServiceBot(Liaisons(Path("inutilise"))).canal == "telegram"
    assert telegram.TEXTES_TELEGRAM.non_lie == telegram.NON_LIE
    assert "Telegram" in telegram.NON_LIE
    assert bot_service.LONGUEUR_MAX == telegram.LONGUEUR_MAX == 4000


def test_ancienne_table_telegram_migree(tmp_path):
    # Base créée avant le service commun : colonne telegram_id.
    chemin = tmp_path / "telegram.sqlite"
    with sqlite3.connect(chemin) as conn:
        conn.execute(
            "CREATE TABLE liaisons (telegram_id INTEGER PRIMARY KEY, "
            "cle TEXT NOT NULL, identifiant TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO liaisons VALUES (5, 'cle-ancienne', 'tech.casa')")
    conn.close()
    liaisons = Liaisons(chemin)
    assert liaisons.cle(5) == "cle-ancienne"
    liaisons.enregistrer(6, "cle-neuve", "chef.casa")
    liaisons.oublier(5)
    assert (liaisons.cle(5), liaisons.cle(6)) == (None, "cle-neuve")


FIGURES = [
    {"legende": "manuel.pdf, page 4 — figure : a.png", "contenu": b"a", "citee": True},
    {"legende": "manuel.pdf, page 9 — figure : b.png", "contenu": b"b", "citee": False},
]


def service_figures(tmp_path, avec_figures):
    api = SimpleNamespace(
        ErreurAPI=api_client.ErreurAPI,
        poser_question=lambda question, photo="", *, cle: {
            "reponse": "Voir manuel.pdf, page 4.",
            "figures": FIGURES,
        },
    )
    bot = ServiceBot(
        Liaisons(tmp_path / "discord.sqlite"),
        api=api,
        limite=LimiteDebit(100, 60),
        canal="discord",
        textes=TEXTES,
        avec_figures=avec_figures,
    )
    bot.liaisons.enregistrer(7, "cle-dc", "tech.casa")
    return bot


def test_figures_des_pages_citees_remises_une_seule_fois(tmp_path):
    bot = service_figures(tmp_path, avec_figures=True)
    assert asyncio.run(bot.demander(7, "Voyant ?")) == "Voir manuel.pdf, page 4."
    # Seule l'illustration d'une page citée dans la réponse est remise au canal.
    assert bot.prendre_figures(7) == FIGURES[:1]
    assert bot.prendre_figures(7) == []


def test_sans_option_figures_rien_n_est_garde(tmp_path):
    bot = service_figures(tmp_path, avec_figures=False)
    asyncio.run(bot.demander(7, "Voyant ?"))
    assert bot.prendre_figures(7) == []
