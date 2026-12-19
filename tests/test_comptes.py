"""Comptes de démonstration en SQLite, clés hachées et identité de l'appelant."""

import sqlite3

import pytest
from fastapi import HTTPException

from maintidoc import config
from maintidoc.security import comptes, identite


@pytest.fixture
def cles(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    return comptes.creer_comptes_demo()


def test_init_cree_quatre_comptes_haches(cles):
    assert set(cles) == {"tech.casa", "tech.rabat", "chef.casa", "admin"}
    assert len(set(cles.values())) == 4
    contenu = comptes.chemin_comptes().read_bytes()
    assert all(cle.encode() not in contenu for cle in cles.values())
    with sqlite3.connect(comptes.chemin_comptes()) as conn:
        assert [
            n for (n,) in conn.execute("SELECT nom FROM roles ORDER BY niveau")
        ] == [
            "technicien",
            "chef_equipe",
            "admin",
        ]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO utilisateurs VALUES ('x', 'lecteur', 'CASA', 'e')"
            )
    assert comptes.compte_par_cle(cles["tech.casa"]) == {
        "identifiant": "tech.casa",
        "role": "technicien",
        "sites": ["CASA"],
    }
    assert comptes.compte("chef.casa") == {
        "identifiant": "chef.casa",
        "role": "chef_equipe",
        "sites": ["CASA"],
    }
    assert comptes.compte("admin")["sites"] == ["CASA", "RABAT"]
    assert comptes.compte_par_cle("mauvaise") is None
    assert comptes.compte_par_cle("") is None
    assert comptes.compte("inconnu") is None


def test_init_refuse_d_ecraser_sans_remplacer(cles):
    with pytest.raises(FileExistsError):
        comptes.creer_comptes_demo()
    nouvelles = comptes.creer_comptes_demo(remplacer=True)
    assert nouvelles["tech.casa"] != cles["tech.casa"]
    assert comptes.compte_par_cle(cles["tech.casa"]) is None


def test_commande_init_affiche_les_cles_une_fois(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DATA", tmp_path)
    comptes.main(["init"])
    sortie = capsys.readouterr().out
    for identifiant in ("tech.casa", "tech.rabat", "chef.casa", "admin"):
        assert identifiant in sortie
    assert "ne seront plus affichées" in sortie
    with pytest.raises(SystemExit):
        comptes.main(["init"])


@pytest.mark.parametrize(
    "entete, detail",
    [
        (None, "Clé d'accès requise"),
        ("Bearer mauvaise", "Clé d'accès invalide"),
        ("Basic abc", "Clé d'accès requise"),
        ("Bearer ", "Clé d'accès requise"),
    ],
)
def test_cle_absente_ou_invalide_401(cles, entete, detail):
    with pytest.raises(HTTPException) as erreur:
        identite.utilisateur_courant(entete)
    assert erreur.value.status_code == 401
    assert erreur.value.detail.startswith(detail)


def test_utilisateur_courant_depuis_la_cle(cles):
    assert identite.utilisateur_courant(
        f"Bearer {cles['chef.casa']}"
    ) == identite.Utilisateur("chef.casa", "chef_equipe", ("CASA",))
    utilisateur = identite.utilisateur_courant(f"Bearer {cles['tech.rabat']}")
    assert utilisateur.en_dict() == {
        "identifiant": "tech.rabat",
        "role": "technicien",
        "sites": ["RABAT"],
    }


def test_fichier_de_comptes_absent_401_cite_la_commande(cles):
    comptes.chemin_comptes().unlink()
    with pytest.raises(HTTPException) as erreur:
        identite.utilisateur_courant(f"Bearer {cles['tech.casa']}")
    assert erreur.value.status_code == 401
    assert "uv run maintidoc-comptes init" in erreur.value.detail


def test_gestion_du_corpus_exige_un_chef_d_equipe():
    with pytest.raises(HTTPException) as erreur:
        identite.gestionnaire_corpus(identite.Utilisateur("t", "technicien", ("CASA",)))
    assert erreur.value.status_code == 403
    assert erreur.value.detail == identite.RESERVE_GESTION_CORPUS
    chef = identite.Utilisateur("c", "chef_equipe", ("CASA",))
    assert identite.gestionnaire_corpus(chef) is chef
