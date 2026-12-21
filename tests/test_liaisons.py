"""Liaison d'un compte à un canal (Telegram ou Discord) par code à usage unique, côté serveur."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from maintidoc import config
from maintidoc.api import client as api_client
from maintidoc.api import main as api_main
from maintidoc.security import comptes, liaisons
from maintidoc.security.limites import LimiteDebit

T0 = datetime(2026, 12, 20, 1, 0, tzinfo=timezone.utc)


@pytest.fixture
def cles(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    return comptes.creer_comptes_demo()


def test_code_a_usage_unique_donne_une_cle_du_meme_compte(cles):
    code, expire_le = liaisons.creer_code("tech.casa", maintenant=T0)
    assert len(code) == liaisons.LONGUEUR_CODE
    assert set(code) <= set(liaisons.ALPHABET)
    assert expire_le == T0 + liaisons.DUREE_CODE
    saisie = f" {code[:4].lower()}-{code[4:]} "  # saisie libre : casse, tiret, espaces
    cle, compte = liaisons.utiliser_code(saisie, "telegram", maintenant=T0)
    assert compte == comptes.compte("tech.casa")
    assert comptes.compte_par_cle(cle) == compte
    assert cle != cles["tech.casa"]
    # Usage unique.
    assert liaisons.utiliser_code(code, "telegram", maintenant=T0) is None


def test_code_expire_ou_remplace_refuse(cles):
    code, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    plus_tard = T0 + liaisons.DUREE_CODE + timedelta(seconds=1)
    assert liaisons.utiliser_code(code, "telegram", maintenant=plus_tard) is None
    ancien, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    nouveau, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    assert liaisons.utiliser_code(ancien, "telegram", maintenant=T0) is None
    assert liaisons.utiliser_code(nouveau, "telegram", maintenant=T0) is not None
    assert liaisons.utiliser_code("", "telegram", maintenant=T0) is None


def test_base_ne_garde_ni_code_ni_cle_en_clair(cles):
    code, _ = liaisons.creer_code("chef.casa", maintenant=T0)
    contenu = comptes.chemin_comptes().read_bytes()
    assert code.encode() not in contenu
    cle, _ = liaisons.utiliser_code(code, "telegram", maintenant=T0)
    assert cle.encode() not in comptes.chemin_comptes().read_bytes()


def test_nouvelle_initialisation_des_comptes_efface_les_liaisons(cles):
    code, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    cle, _ = liaisons.utiliser_code(code, "telegram", maintenant=T0)
    comptes.creer_comptes_demo(remplacer=True)
    assert comptes.compte_par_cle(cle) is None


@pytest.fixture
def client(cles):
    return TestClient(api_main.app, base_url=config.API_URL)


def test_api_lie_un_canal_puis_la_cle_liee_s_authentifie(cles, client):
    entete = {"Authorization": f"Bearer {cles['tech.casa']}"}
    reponse = client.post("/liaisons/code", headers=entete)
    assert reponse.status_code == 201
    code = reponse.json()["code"]
    lien = client.post("/liaisons", json={"code": code, "canal": "telegram"})
    assert lien.status_code == 201
    corps = lien.json()
    assert corps["compte"]["identifiant"] == "tech.casa"
    moi = client.get("/moi", headers={"Authorization": f"Bearer {corps['cle']}"})
    assert moi.json()["identifiant"] == "tech.casa"
    refus = client.post("/liaisons", json={"code": code, "canal": "telegram"})
    assert refus.status_code == 400
    assert refus.json()["detail"] == liaisons.CODE_INVALIDE


def test_api_code_exige_un_compte(client):
    assert client.post("/liaisons/code").status_code == 401


def test_api_essais_de_code_limites(client, monkeypatch):
    monkeypatch.setattr(api_main, "LIMITE_LIAISONS", LimiteDebit(2, 60))
    statuts = [
        client.post(
            "/liaisons", json={"code": "AAAAAAAA", "canal": "telegram"}
        ).status_code
        for _ in range(3)
    ]
    assert statuts == [400, 400, 429]


def test_client_api_liaison_de_bout_en_bout(cles, monkeypatch):
    monkeypatch.setattr(
        api_client,
        "_client",
        lambda timeout: TestClient(api_main.app, base_url=config.API_URL),
    )
    code = api_client.code_liaison(cle=cles["chef.casa"])["code"]
    lien = api_client.lier_compte(code, "telegram")
    assert lien["compte"]["role"] == "chef_equipe"
    assert api_client.moi(cle=lien["cle"])["identifiant"] == "chef.casa"
    with pytest.raises(api_client.ErreurAPI, match="Code de liaison invalide"):
        api_client.lier_compte(code, "telegram")


def test_liaison_discord_cree_une_cle_du_canal_discord(cles):
    code, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    cle, compte = liaisons.utiliser_code(code, "discord", maintenant=T0)
    assert compte["identifiant"] == "tech.casa"
    assert comptes.compte_par_cle(cle) == compte
    with comptes.ouvrir() as conn:
        canaux = [ligne[0] for ligne in conn.execute("SELECT canal FROM cles_liaison")]
    assert canaux == ["discord"]


def test_canal_inconnu_refuse(cles):
    code, _ = liaisons.creer_code("tech.casa", maintenant=T0)
    with pytest.raises(ValueError, match="Canal inconnu"):
        liaisons.utiliser_code(code, "slack", maintenant=T0)


def test_api_lie_un_compte_discord_et_refuse_un_canal_inconnu(cles, client):
    entete = {"Authorization": f"Bearer {cles['tech.casa']}"}
    code = client.post("/liaisons/code", headers=entete).json()["code"]
    assert (
        client.post("/liaisons", json={"code": code, "canal": "slack"}).status_code
        == 422
    )
    lien = client.post("/liaisons", json={"code": code, "canal": "discord"})
    assert lien.status_code == 201
    assert lien.json()["compte"]["identifiant"] == "tech.casa"
