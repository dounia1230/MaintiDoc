"""Bot Telegram sans réseau : l'API et le téléchargement des photos sont simulés."""

import asyncio
from types import SimpleNamespace

import pytest
from aiogram import Bot, Dispatcher
from aiogram.types import Update

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.bot import telegram
from maintidoc.security.limites import LimiteDebit

COMPTE = {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]}
REPONSE = (
    "Ajoutez du papier (manuel.pdf, page 2).\n\nSources consultées :\n"
    "- manuel.pdf, page 2"
)
BROUILLON = {
    "id": "b1",
    "equipement": "IMP-CASA-01",
    "titre": "Bourrage papier récurrent",
    "description": "Bourrages répétés au bac arrière.",
    "empreinte": "e" * 64,
    "expire_le": "2026-12-20T01:15:00Z",
}
TICKET_CREE = "Ticket T-0004 créé pour IMP-CASA-01 : « Bourrage papier récurrent »."
ALICE, BOB = 101, 202


def reponse_question(question):
    if question.startswith("Créer un ticket"):
        return {
            "conversation_id": "c1",
            "statut": "approbation_requise",
            "reponse": "Historique consulté. Un brouillon est proposé.",
            "parcours": [],
            "brouillon": BROUILLON,
        }
    return {"conversation_id": "c0", "reponse": REPONSE, "parcours": []}


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    appels = []

    def noter(nom):
        def appel(*args, **kwargs):
            appels.append((nom, args, kwargs))
            return reponses[nom](*args, **kwargs)

        return appel

    reponses = {
        "lier_compte": lambda code, canal="telegram": {
            "cle": "cle-tg",
            "compte": COMPTE,
        },
        "poser_question": lambda question, photo_reference="", *, cle: reponse_question(
            question
        ),
        "importer_photo": lambda nom, contenu, *, cle: "photo_abc.jpg",
        "historique_equipement": lambda equipement, *, cle: {
            "equipement": {
                "id": equipement,
                "modele": "Epson ET-2850",
                "site": "CASA",
                "numero_serie": "X1",
                "mise_en_service": "2024-01-10",
            },
            "interventions": [
                {
                    "date": "2026-11-02",
                    "type": "corrective",
                    "resume": "Remplacement du rouleau",
                    "intervenant": "tech.casa",
                }
            ],
        },
        "tickets_ouverts": lambda equipement, *, cle: {
            "equipement": equipement,
            "tickets": [
                {
                    "id": "T-0001",
                    "equipement": equipement,
                    "titre": "Voyant encre",
                    "description": "Voyant allumé.",
                    "statut": "ouvert",
                    "cree_par": "tech.casa",
                    "cree_le": "2026-12-01T09:00:00",
                }
            ],
        },
        "approuver": lambda conversation_id, decision, empreinte, *, cle: {
            "conversation_id": conversation_id,
            "statut": "terminee",
            "reponse": TICKET_CREE if decision == "approuver" else "Brouillon annulé.",
            "parcours": [],
        },
    }
    api = SimpleNamespace(ErreurAPI=api_client.ErreurAPI)
    for nom in reponses:
        setattr(api, nom, noter(nom))
    liaisons = telegram.Liaisons(telegram.chemin_liaisons())
    service = telegram.ServiceBot(liaisons, api=api, limite=LimiteDebit(100, 60))
    return SimpleNamespace(
        service=service, appels=appels, reponses=reponses, liaisons=liaisons
    )


def executer(coroutine):
    return asyncio.run(coroutine)


def lier(bot, utilisateur=ALICE):
    return executer(bot.service.demarrer(utilisateur, "ABCD-2345"))


def noms(appels):
    return [nom for nom, *_ in appels]


def test_sans_liaison_les_commandes_expliquent_comment_lier(bot):
    assert executer(bot.service.demander(ALICE, "E02 ?")) == telegram.NON_LIE
    assert executer(bot.service.historique(ALICE, "IMP-CASA-01")) == telegram.NON_LIE
    assert bot.appels == []
    assert "/start" in executer(bot.service.demarrer(ALICE, ""))


def test_start_avec_code_lie_le_compte_et_garde_la_cle_hors_de_git(bot):
    reponse = lier(bot)
    assert "tech.casa" in reponse and "technicien" in reponse
    assert bot.appels == [("lier_compte", ("ABCD-2345", "telegram"), {})]
    assert bot.liaisons.cle(ALICE) == "cle-tg"
    # La liaison survit à un redémarrage du bot ; elle est sous data/securite (ignoré).
    assert telegram.Liaisons(telegram.chemin_liaisons()).cle(ALICE) == "cle-tg"
    assert telegram.chemin_liaisons().parent.name == "securite"


def test_code_refuse_ne_lie_rien(bot):
    def refuser(code, canal="telegram"):
        raise api_client.ErreurAPI("Code de liaison invalide ou expiré.")

    bot.reponses["lier_compte"] = refuser
    assert "Code de liaison invalide" in lier(bot)
    assert bot.liaisons.cle(ALICE) is None


def test_ask_transmet_la_question_avec_la_cle_liee(bot):
    lier(bot)
    assert executer(bot.service.demander(ALICE, "Que signifie E02 ?")) == REPONSE
    assert bot.appels[-1] == (
        "poser_question",
        ("Que signifie E02 ?", ""),
        {"cle": "cle-tg"},
    )
    assert executer(bot.service.demander(ALICE, "  ")) == telegram.USAGE_ASK


def test_reponse_trop_longue_coupee_pour_telegram(bot):
    lier(bot)
    bot.reponses["poser_question"] = lambda question, photo_reference="", *, cle: {
        "reponse": "x" * 6000,
        "parcours": [],
    }
    reponse = executer(bot.service.demander(ALICE, "Longue ?"))
    assert len(reponse) <= telegram.LONGUEUR_MAX
    assert reponse.endswith("…")


def test_photo_puis_analyze_envoie_la_reference(bot):
    lier(bot)
    assert executer(bot.service.analyser(ALICE, "Quel voyant ?")) == telegram.SANS_PHOTO
    reponse = executer(bot.service.recevoir_photo(ALICE, "tg.jpg", b"jpeg", ""))
    assert reponse == telegram.PHOTO_RECUE
    assert bot.appels[-1] == ("importer_photo", ("tg.jpg", b"jpeg"), {"cle": "cle-tg"})
    assert executer(bot.service.analyser(ALICE, "Quel voyant ?")) == REPONSE
    assert bot.appels[-1] == (
        "poser_question",
        ("Quel voyant ?", "photo_abc.jpg"),
        {"cle": "cle-tg"},
    )


def test_photo_avec_legende_analysee_aussitot(bot):
    lier(bot)
    reponse = executer(
        bot.service.recevoir_photo(ALICE, "tg.jpg", b"jpeg", "/analyze Quel voyant ?")
    )
    assert reponse == REPONSE
    assert noms(bot.appels)[-2:] == ["importer_photo", "poser_question"]
    assert bot.appels[-1][1] == ("Quel voyant ?", "photo_abc.jpg")


def test_history_et_tickets_lisibles(bot):
    lier(bot)
    historique = executer(bot.service.historique(ALICE, " imp-casa-01 "))
    assert bot.appels[-1] == (
        "historique_equipement",
        ("IMP-CASA-01",),
        {"cle": "cle-tg"},
    )
    assert "IMP-CASA-01 — Epson ET-2850, site CASA" in historique
    assert "2026-11-02 · corrective · Remplacement du rouleau (tech.casa)" in historique
    tickets = executer(bot.service.tickets(ALICE, "IMP-CASA-01"))
    assert "T-0001 (2026-12-01) : Voyant encre" in tickets
    assert executer(bot.service.tickets(ALICE, "")) == telegram.USAGE_EQUIPEMENT


def test_create_ticket_affiche_le_brouillon_puis_approve_avec_son_empreinte(bot):
    lier(bot)
    brouillon = executer(
        bot.service.creer_ticket(ALICE, "IMP-CASA-01 bourrages répétés")
    )
    assert bot.appels[-1][1][0] == "Créer un ticket pour IMP-CASA-01 bourrages répétés"
    assert "Titre : Bourrage papier récurrent" in brouillon
    assert "Description : Bourrages répétés au bac arrière." in brouillon
    assert (
        "01:15 UTC" in brouillon and "/approve" in brouillon and "/cancel" in brouillon
    )
    # Bob ne peut pas approuver le brouillon d'Alice : chaque compte a le sien.
    lier(bot, BOB)
    assert executer(bot.service.decider(BOB, "approuver")) == telegram.SANS_BROUILLON
    assert executer(bot.service.decider(ALICE, "approuver")) == TICKET_CREE
    assert bot.appels[-1] == (
        "approuver",
        ("c1", "approuver", "e" * 64),
        {"cle": "cle-tg"},
    )
    # Une seconde approbation ne recrée rien.
    assert executer(bot.service.decider(ALICE, "approuver")) == telegram.SANS_BROUILLON
    assert noms(bot.appels).count("approuver") == 1


def test_cancel_abandonne_le_brouillon(bot):
    lier(bot)
    executer(bot.service.creer_ticket(ALICE, "IMP-CASA-01 bourrages"))
    assert executer(bot.service.decider(ALICE, "annuler")) == "Brouillon annulé."
    assert bot.appels[-1][1][1] == "annuler"
    assert executer(bot.service.decider(ALICE, "annuler")) == telegram.SANS_BROUILLON


def test_echec_de_creation_garde_le_brouillon(bot):
    lier(bot)
    executer(bot.service.creer_ticket(ALICE, "IMP-CASA-01 bourrages"))
    bot.reponses["approuver"] = lambda *args, cle: {
        "statut": "approbation_requise",
        "reponse": "",
        "erreur": "Serveur de maintenance injoignable.",
    }
    assert "injoignable" in executer(bot.service.decider(ALICE, "approuver"))
    bot.reponses["approuver"] = lambda *args, cle: {
        "statut": "terminee",
        "reponse": TICKET_CREE,
    }
    assert executer(bot.service.decider(ALICE, "approuver")) == TICKET_CREE


def test_create_ticket_sans_identifiant_donne_l_usage(bot):
    lier(bot)
    assert (
        executer(bot.service.creer_ticket(ALICE, "ça bourre")) == telegram.USAGE_TICKET
    )
    assert "poser_question" not in noms(bot.appels)


def test_cle_revoquee_oublie_la_liaison(bot):
    lier(bot)

    def refuser(question, photo_reference="", *, cle):
        raise api_client.ErreurAPI("Clé d'accès invalide.")

    bot.reponses["poser_question"] = refuser
    assert executer(bot.service.demander(ALICE, "E02 ?")) == telegram.LIAISON_PERDUE
    assert bot.liaisons.cle(ALICE) is None


def test_messages_limites_par_utilisateur(bot):
    service = telegram.ServiceBot(
        bot.liaisons, api=bot.service.api, limite=LimiteDebit(2, 60)
    )
    lier(bot)
    assert executer(service.demander(ALICE, "E02 ?")) == REPONSE
    assert executer(service.demander(ALICE, "E02 ?")) == REPONSE
    refus = executer(service.demander(ALICE, "E02 ?"))
    assert refus.startswith("Trop de messages")
    assert noms(bot.appels).count("poser_question") == 2


def message(texte=None, utilisateur=ALICE, **champs):
    contenu = {
        "message_id": 1,
        "date": 0,
        "chat": {"id": utilisateur, "type": "private"},
        "from": {"id": utilisateur, "is_bot": False, "first_name": "Technicien"},
        **champs,
    }
    if texte is not None:
        contenu["text"] = texte
    return Update.model_validate({"update_id": 1, "message": contenu})


def test_routeur_relie_les_commandes_au_service(bot):
    async def scenario():
        telecharges = []

        async def telecharger(robot, identifiant):
            telecharges.append(identifiant)
            return b"jpeg"

        distributeur = Dispatcher()
        distributeur.include_router(telegram.creer_routeur(bot.service, telecharger))
        robot = Bot("42:TEST")
        reponses = {}
        for texte in (
            "/start ABCD2345",
            "/ask Que signifie E02 ?",
            "/history IMP-CASA-01",
            "/tickets IMP-CASA-01",
            "/create_ticket IMP-CASA-01 bourrages",
            "/approve",
            "bonjour",
        ):
            reponses[texte] = (
                await distributeur.feed_update(robot, message(texte))
            ).text
        photo = message(
            caption="/analyze Quel voyant ?",
            photo=[
                {"file_id": "petite", "file_unique_id": "p", "width": 90, "height": 90},
                {
                    "file_id": "grande",
                    "file_unique_id": "g",
                    "width": 800,
                    "height": 800,
                },
            ],
        )
        reponses["photo"] = (await distributeur.feed_update(robot, photo)).text
        await robot.session.close()
        return reponses, telecharges

    reponses, telecharges = asyncio.run(scenario())
    assert "tech.casa" in reponses["/start ABCD2345"]
    assert reponses["/ask Que signifie E02 ?"] == REPONSE
    assert "Epson ET-2850" in reponses["/history IMP-CASA-01"]
    assert "T-0001" in reponses["/tickets IMP-CASA-01"]
    assert "/approve" in reponses["/create_ticket IMP-CASA-01 bourrages"]
    assert reponses["/approve"] == TICKET_CREE
    assert reponses["bonjour"] == telegram.AIDE
    assert reponses["photo"] == REPONSE
    assert telecharges == ["grande"]  # la plus grande taille de la photo


def test_lancement_sans_jeton_explique_la_configuration(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(SystemExit, match="TELEGRAM_BOT_TOKEN"):
        telegram.main()
