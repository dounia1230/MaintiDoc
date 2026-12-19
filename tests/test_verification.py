"""Vérification humaine des exemples dans le terminal."""

import json

import pytest

from maintidoc import config
from maintidoc.training import dataset, verification


def ex(id, split="train", **champs):
    return {
        "id": id,
        "split": split,
        "statut": "a_verifier",
        "langue": "fr",
        "type": "texte",
        "question": "Où est le bac ?",
        "reponse": "À l'avant.",
        "citation": {"fichier": "m.pdf", "page": 2},
        "image": None,
        "positif": {"texte": "Le bac est à l'avant.", "score_base": 0.7},
        "negatifs": [{"texte": "N"}],
        "verifie_par": None,
        "origine": "generee",
        **champs,
    }


def lancer(tmp_path, exemples, saisies, **options):
    chemin = tmp_path / "exemples.jsonl"
    dataset.ecrire_exemples(chemin, exemples)
    sorties, reponses = [], iter(saisies)

    def lire(invite):
        reponse = next(reponses)
        if isinstance(reponse, BaseException):
            raise reponse
        return reponse

    bilan = verification.verifier(
        chemin, "Dounia", lire=lire, ecrire=sorties.append, **options
    )
    return bilan, {e["id"]: e for e in dataset.lire_exemples(chemin)}, sorties


def test_ordre_test_val_train_et_validation(tmp_path):
    bilan, resultat, sorties = lancer(
        tmp_path, [ex("a"), ex("b", "val"), ex("c", "test")], ["v", "v", "v"]
    )
    assert bilan == {"valide": 3, "rejete": 0, "passe": 0}
    assert [ligne.split()[1] for ligne in sorties if ligne.startswith("[")] == [
        "c",
        "b",
        "a",
    ]
    assert all(
        e["statut"] == "valide" and e["verifie_par"] == "Dounia"
        for e in resultat.values()
    )


def test_rejet_puis_quitter_sauvegarde_la_progression(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a"), ex("b")], ["r", "x"])
    assert (
        resultat["a"]["statut"] == "rejete" and resultat["a"]["verifie_par"] == "Dounia"
    )
    assert resultat["b"]["statut"] == "a_verifier"


def test_correction_de_question_remet_les_negatifs_a_calculer(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a")], ["q", "Comment vider le bac ?"])
    e = resultat["a"]
    assert e["question"] == "Comment vider le bac ?" and e["origine"] == "corrigee"
    assert e["negatifs"] is None and e["positif"]["score_base"] is None
    assert e["statut"] == "valide"


def test_correction_de_reponse_garde_les_negatifs(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a")], ["a", "Tirez le bac vers vous."])
    assert resultat["a"]["reponse"] == "Tirez le bac vers vous."
    assert (
        resultat["a"]["negatifs"] == [{"texte": "N"}]
        and resultat["a"]["origine"] == "corrigee"
    )


@pytest.mark.parametrize("interruption", [EOFError(), KeyboardInterrupt()])
def test_fin_de_saisie_ou_ctrl_c_arrete_sans_perte(tmp_path, interruption):
    bilan, resultat, _ = lancer(tmp_path, [ex("a"), ex("b")], ["v", interruption])
    assert bilan == {"valide": 1, "rejete": 0, "passe": 0}
    assert (
        resultat["a"]["statut"] == "valide" and resultat["b"]["statut"] == "a_verifier"
    )


def test_image_ouverte_puis_meme_exemple(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    ouverts = []
    _, resultat, _ = lancer(
        tmp_path,
        [ex("a", image="processed/figures/m/p.png")],
        ["i", "z", "v"],
        ouvrir=ouverts.append,
    )
    assert ouverts == [tmp_path / "processed" / "figures" / "m" / "p.png"]
    assert resultat["a"]["statut"] == "valide"


def test_deja_verifies_ignores_et_nom_obligatoire(tmp_path):
    bilan, _, sorties = lancer(tmp_path, [ex("a", statut="valide")], [])
    assert bilan == {"valide": 0, "rejete": 0, "passe": 0}
    with pytest.raises(ValueError):
        verification.verifier(tmp_path / "exemples.jsonl", "  ")


def test_affiche_question_passage_reponse_courte_et_citation(tmp_path):
    _, _, sorties = lancer(tmp_path, [ex("a")], ["s"])
    assert "Question : Où est le bac ?" in sorties
    assert "Réponse courte : À l'avant." in sorties
    assert "Citation : m.pdf, page 2" in sorties
    assert "Passage : Le bac est à l'avant." in sorties


def test_reponse_corrigee_utilisee_dans_l_export_qwen_vl(tmp_path):
    from maintidoc.training import exports

    identifiant = next(
        c * 12 for c in "fedcba9876543210" if not exports.sans_reponse(c * 12)
    )
    exemple = ex(
        identifiant,
        element=identifiant,
        famille="imprimante",
        negatifs=[
            {"texte": "N", "fichier": "m.pdf", "page": 9, "type": "texte", "rang": 4}
        ],
    )
    _, resultat, _ = lancer(tmp_path, [exemple], ["a", "Tirez le bac vers vous."])
    sortie = tmp_path / "export"
    exports.exporter_llamafactory(list(resultat.values()), sortie)
    (entree,) = json.loads((sortie / "maintidoc_train.json").read_text("utf-8"))
    assistant = json.loads(entree["messages"][-1]["content"])
    assert assistant["reponse"] == "Tirez le bac vers vous."
    assert assistant["sources"][0] == {"source": "m.pdf", "page": 2, "figure": None}
