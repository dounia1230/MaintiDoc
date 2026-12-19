"""Route d'approbation : contrôles dans l'ordre de la spec, graphe simulé."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from maintidoc import config
from maintidoc.api import main as api_main
from maintidoc.security.identite import Utilisateur, utilisateur_courant
from maintidoc.security.jetons import empreinte_brouillon, verifier

EQUIPEMENT = "IMP-CASA-01"
TITRE = "Bourrage papier récurrent"
DESCRIPTION = "Bourrages répétés au bac arrière depuis la dernière intervention."
EMPREINTE = empreinte_brouillon(EQUIPEMENT, TITRE, DESCRIPTION)
TECHNICIEN = Utilisateur("tech.casa", "technicien", ("CASA",))
# Rôle absent de la base (refusé par sa contrainte) : contrôle de défense en profondeur.
SANS_DROIT = Utilisateur("invite.casa", "invite", ("CASA",))
TICKET = {
    "id": "T-0004",
    "equipement": EQUIPEMENT,
    "titre": TITRE,
    "deja_cree": False,
}


def brouillon(expire_dans=timedelta(minutes=15)):
    return {
        "id": "b1",
        "equipement": EQUIPEMENT,
        "titre": TITRE,
        "description": DESCRIPTION,
        "empreinte": EMPREINTE,
        "expire_le": (datetime.now(timezone.utc) + expire_dans).isoformat(),
    }


def resultat(conversation_id, statut, **champs):
    return {
        "conversation_id": conversation_id,
        "statut": statut,
        "reponse": champs.pop("reponse", "Réponse de maintenance."),
        "parcours": ["Orchestrateur", "Identification de l'équipement"],
        "brouillon": None,
        "ticket": None,
        "clarification": None,
        "erreur": None,
        **champs,
    }


@pytest.fixture
def api_maintenance(monkeypatch, tmp_path, secret):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(api_main, "VERROUS", {})
    fils = {}
    appels_interroger = []
    appels_reprendre = []

    def fil(conversation_id, proprietaire=TECHNICIEN, **options):
        fils[conversation_id] = {
            "utilisateur": proprietaire.en_dict(),
            "brouillon": brouillon(**options),
            "en_attente": True,
            "resultat": None,
        }

    async def interroger(question, photo_reference="", **options):
        appels_interroger.append({"question": question, **options})
        fil("c1")
        return resultat("c1", "approbation_requise", brouillon=fils["c1"]["brouillon"])

    async def reprendre(conversation_id, decision, suivi=None):
        appels_reprendre.append((conversation_id, decision))
        await asyncio.sleep(0.05)
        if decision["decision"] == "annuler":
            final = resultat(conversation_id, "terminee", reponse="Brouillon annulé.")
        else:
            final = resultat(conversation_id, "terminee", ticket=TICKET)
        fils[conversation_id] |= {"en_attente": False, "resultat": final}
        return final

    async def etat_conversation(conversation_id):
        return fils.get(conversation_id)

    monkeypatch.setattr(api_main, "interroger", interroger)
    monkeypatch.setattr(api_main, "reprendre", reprendre)
    monkeypatch.setattr(api_main, "etat_conversation", etat_conversation)
    connecte = SimpleNamespace(utilisateur=TECHNICIEN)
    api_main.app.dependency_overrides[utilisateur_courant] = lambda: (
        connecte.utilisateur
    )
    client = TestClient(api_main.app, base_url=config.API_URL)

    def approuver(decision, empreinte, conversation_id="c1"):
        return client.post(
            f"/conversations/{conversation_id}/approbation",
            json={"decision": decision, "empreinte": empreinte},
        )

    yield SimpleNamespace(
        client=client,
        fil=fil,
        fils=fils,
        connecte=connecte,
        approuver=approuver,
        appels_interroger=appels_interroger,
        appels_reprendre=appels_reprendre,
    )
    api_main.app.dependency_overrides.clear()


def test_question_renvoie_le_brouillon_et_transmet_le_compte(api_maintenance):
    r = api_maintenance.client.post(
        "/questions", json={"question": "IMP-CASA-01 bourrage"}
    )
    assert r.status_code == 200
    corps = r.json()
    assert corps["statut"] == "approbation_requise"
    assert corps["conversation_id"] == "c1"
    assert corps["brouillon"]["equipement"] == EQUIPEMENT
    assert corps["brouillon"]["empreinte"] == EMPREINTE
    assert corps["sources"] == [] and corps["figures"] == []
    assert api_maintenance.appels_interroger[-1]["utilisateur"] == {
        "identifiant": "tech.casa",
        "role": "technicien",
        "sites": ["CASA"],
    }


def test_approbation_signe_le_jeton_du_contenu_affiche(api_maintenance):
    api_maintenance.fil("c1")
    r = api_maintenance.approuver("approuver", EMPREINTE)
    assert r.status_code == 200
    assert r.json()["ticket"]["id"] == "T-0004"
    assert r.json()["statut"] == "terminee"
    conversation_id, decision = api_maintenance.appels_reprendre[0]
    assert conversation_id == "c1" and decision["decision"] == "approuver"
    charge = verifier(decision["jeton"], "approbation")
    assert (
        charge["utilisateur"],
        charge["equipement"],
        charge["empreinte"],
        charge["brouillon"],
    ) == ("tech.casa", EQUIPEMENT, EMPREINTE, "b1")


@pytest.mark.parametrize(
    "cas, code, extrait",
    [
        ("autre_compte", 403, "appartient à un autre compte"),
        ("empreinte", 409, "Le brouillon a changé"),
        ("expire", 410, "Brouillon expiré"),
        ("inconnu", 404, "reposez la question"),
        ("role_sans_ticket", 403, "ne permet pas de créer un ticket"),
        ("sans_secret", 503, "MAINTIDOC_SECRET"),
    ],
)
def test_refus_d_approbation(cas, code, extrait, api_maintenance, monkeypatch):
    empreinte = EMPREINTE
    conversation_id = "c1"
    if cas == "autre_compte":
        api_maintenance.fil(
            "c1", proprietaire=Utilisateur("tech.rabat", "technicien", ("RABAT",))
        )
    elif cas == "empreinte":
        api_maintenance.fil("c1")
        empreinte = "0" * 64
    elif cas == "expire":
        api_maintenance.fil("c1", expire_dans=timedelta(seconds=-1))
    elif cas == "inconnu":
        conversation_id = "inconnu"
    elif cas == "role_sans_ticket":
        api_maintenance.fil("c1", proprietaire=SANS_DROIT)
        api_maintenance.connecte.utilisateur = SANS_DROIT
    elif cas == "sans_secret":
        api_maintenance.fil("c1")
        monkeypatch.delenv("MAINTIDOC_SECRET")
    r = api_maintenance.approuver("approuver", empreinte, conversation_id)
    assert r.status_code == code
    assert extrait in r.json()["detail"]
    assert api_maintenance.appels_reprendre == []


def test_second_clic_renvoie_le_meme_ticket(api_maintenance):
    api_maintenance.fil("c1")
    premier = api_maintenance.approuver("approuver", EMPREINTE)
    second = api_maintenance.approuver("approuver", EMPREINTE)
    assert premier.status_code == second.status_code == 200
    assert premier.json()["ticket"] == second.json()["ticket"]
    assert len(api_maintenance.appels_reprendre) == 1


def test_fil_termine_renvoye_meme_si_le_brouillon_a_expire(api_maintenance):
    api_maintenance.fil("c1")
    api_maintenance.approuver("approuver", EMPREINTE)
    api_maintenance.fils["c1"]["brouillon"] = brouillon(timedelta(seconds=-1))
    r = api_maintenance.approuver("approuver", EMPREINTE)
    assert r.status_code == 200 and r.json()["ticket"]["id"] == "T-0004"


def test_annulation_sans_jeton_meme_expiree(api_maintenance):
    api_maintenance.fil("c1", expire_dans=timedelta(seconds=-1))
    r = api_maintenance.approuver("annuler", EMPREINTE)
    assert r.status_code == 200
    assert r.json()["ticket"] is None
    assert api_maintenance.appels_reprendre == [("c1", {"decision": "annuler"})]


def test_echec_de_creation_renvoie_le_brouillon_et_l_erreur(
    api_maintenance, monkeypatch
):
    api_maintenance.fil("c1")

    async def reprendre(conversation_id, decision, suivi=None):
        return resultat(
            conversation_id,
            "approbation_requise",
            brouillon=api_maintenance.fils["c1"]["brouillon"],
            erreur="Serveur de maintenance injoignable.",
        )

    monkeypatch.setattr(api_main, "reprendre", reprendre)
    r = api_maintenance.approuver("approuver", EMPREINTE)
    assert r.status_code == 200
    corps = r.json()
    assert corps["statut"] == "approbation_requise"
    assert corps["brouillon"]["id"] == "b1"
    assert corps["erreur"] == "Serveur de maintenance injoignable."


def test_panne_inattendue_de_la_reprise_renvoie_503(api_maintenance, monkeypatch):
    api_maintenance.fil("c1")

    async def reprendre(conversation_id, decision, suivi=None):
        raise ConnectionError("Ollama injoignable")

    monkeypatch.setattr(api_main, "reprendre", reprendre)
    r = api_maintenance.approuver("approuver", EMPREINTE)
    assert r.status_code == 503
    assert r.json()["detail"]


def test_clics_simultanes_une_seule_reprise(api_maintenance):
    api_maintenance.fil("c1")

    async def deux_clics():
        transport = httpx.ASGITransport(app=api_main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url=config.API_URL
        ) as client:
            requete = {"decision": "approuver", "empreinte": EMPREINTE}
            return await asyncio.gather(
                client.post("/conversations/c1/approbation", json=requete),
                client.post("/conversations/c1/approbation", json=requete),
            )

    premier, second = asyncio.run(deux_clics())
    assert premier.status_code == second.status_code == 200
    assert premier.json()["ticket"] == second.json()["ticket"]
    assert len(api_maintenance.appels_reprendre) == 1
