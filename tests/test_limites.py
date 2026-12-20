"""Limites d'appels par utilisateur : fenêtre glissante, API (429) et remise à zéro."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from maintidoc import config
from maintidoc.api import main as api_main
from maintidoc.security.identite import Utilisateur, utilisateur_courant
from maintidoc.security.limites import LimiteDebit


class Horloge:
    def __init__(self):
        self.instant = 1000.0

    def __call__(self):
        return self.instant


def test_fenetre_glissante_par_cle():
    horloge = Horloge()
    limite = LimiteDebit(3, 60, horloge=horloge)
    assert [limite.attente("tech.casa") for _ in range(3)] == [0, 0, 0]
    horloge.instant += 15
    assert limite.attente("tech.casa") == pytest.approx(45)
    # Une autre clé a son propre compte.
    assert limite.attente("tech.rabat") == 0
    # Un refus ne prolonge pas l'attente : seules les actions acceptées comptent.
    horloge.instant += 5
    assert limite.attente("tech.casa") == pytest.approx(40)
    horloge.instant += 40
    assert limite.attente("tech.casa") == 0


def test_limite_vide_remet_les_compteurs_a_zero():
    limite = LimiteDebit(1, 60)
    assert limite.attente("a") == 0
    assert limite.attente("a") > 0
    limite.vider()
    assert limite.attente("a") == 0


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)

    async def interroger(question, photo_reference="", **options):
        return {"conversation_id": "c1", "reponse": "Réponse.", "parcours": ["END"]}

    monkeypatch.setattr(api_main, "interroger", interroger)
    etat = SimpleNamespace(
        utilisateur=Utilisateur("tech.casa", "technicien", ("CASA",))
    )
    api_main.app.dependency_overrides[utilisateur_courant] = lambda: etat.utilisateur
    yield SimpleNamespace(
        client=TestClient(api_main.app, base_url=config.API_URL), etat=etat
    )
    api_main.app.dependency_overrides.clear()


def test_questions_limitees_par_utilisateur(api, monkeypatch):
    monkeypatch.setattr(api_main, "LIMITE_QUESTIONS", LimiteDebit(2, 60))
    for _ in range(2):
        assert (
            api.client.post("/questions", json={"question": "E02 ?"}).status_code == 200
        )
    refus = api.client.post("/questions", json={"question": "E02 ?"})
    assert refus.status_code == 429
    assert refus.headers["retry-after"] == "60"
    assert refus.json()["detail"] == "Trop de requêtes : réessayez dans 60 s."
    # Les autres routes et les autres comptes ne sont pas bloqués.
    assert api.client.get("/moi").status_code == 200
    api.etat.utilisateur = Utilisateur("tech.rabat", "technicien", ("RABAT",))
    assert api.client.post("/questions", json={"question": "E02 ?"}).status_code == 200


def test_toutes_les_routes_authentifiees_limitees(api, monkeypatch):
    monkeypatch.setattr(api_main, "LIMITE_REQUETES", LimiteDebit(3, 60))
    assert [api.client.get("/moi").status_code for _ in range(4)] == [
        200,
        200,
        200,
        429,
    ]
    assert api.client.post("/questions", json={"question": "E02 ?"}).status_code == 429


def test_limites_par_defaut_documentees():
    exemple = (config.ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert f"LIMITE_QUESTIONS_MINUTE={config.LIMITE_QUESTIONS_MINUTE}" in exemple
    assert f"LIMITE_REQUETES_MINUTE={config.LIMITE_REQUETES_MINUTE}" in exemple
    assert f"LIMITE_BOT_MINUTE={config.LIMITE_BOT_MINUTE}" in exemple
    assert api_main.LIMITE_QUESTIONS.nombre == config.LIMITE_QUESTIONS_MINUTE
