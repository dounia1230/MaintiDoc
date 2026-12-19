"""Ligne de commande : la question part avec le compte choisi."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

from maintidoc import config
from maintidoc.security import comptes

CHEMIN = Path(__file__).resolve().parents[1] / "clients" / "cli.py"


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    comptes.creer_comptes_demo()
    spec = importlib.util.spec_from_file_location("cli_maintidoc", CHEMIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_question_posee_avec_le_compte_choisi(cli, monkeypatch, capsys):
    recus = []

    async def interroger(question, photo_reference="", suivi=None, utilisateur=None):
        recus.append((question, utilisateur))
        return {"reponse": "Réponse sourcée"}

    monkeypatch.setattr(cli, "interroger", interroger)
    asyncio.run(cli.poser_question("Q", compte="chef.casa"))
    assert recus == [
        ("Q", {"identifiant": "chef.casa", "role": "chef_equipe", "sites": ["CASA"]})
    ]
    assert "Réponse sourcée" in capsys.readouterr().out


def test_compte_inconnu_refuse(cli):
    with pytest.raises(SystemExit, match="Compte inconnu"):
        asyncio.run(cli.poser_question("Q", compte="personne"))
