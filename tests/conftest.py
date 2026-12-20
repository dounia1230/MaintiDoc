"""Fixtures partagées par plusieurs fichiers de tests."""

import pytest

from maintidoc.security import limites


@pytest.fixture(autouse=True)
def debits_neufs():
    """Chaque test part de compteurs vides : les limites d'appels sont globales."""
    limites.vider_tout()
    yield


@pytest.fixture
def secret(monkeypatch):
    """Secret HMAC de test, partagé par l'API et le serveur de maintenance."""
    valeur = "s" * 32
    monkeypatch.setenv("MAINTIDOC_SECRET", valeur)
    return valeur
