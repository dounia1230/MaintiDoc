"""Fixtures partagées par plusieurs fichiers de tests."""

import pytest


@pytest.fixture
def secret(monkeypatch):
    """Secret HMAC de test, partagé par l'API et le serveur de maintenance."""
    valeur = "s" * 32
    monkeypatch.setenv("MAINTIDOC_SECRET", valeur)
    return valeur
