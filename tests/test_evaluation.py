"""Évaluation L2.5 : 20 candidats de la recherche, trois configurations, ventilations."""

import math

import pytest

from aides_dataset import element
from maintidoc.training import dataset, evaluate, negatifs


def test_rang_ndcg_et_mrr():
    assert evaluate.rang_premier_pertinent(["a", "b", "c"], {"c"}) == 3
    assert evaluate.rang_premier_pertinent(["a", "b"], {"z"}) is None
    assert evaluate.ndcg_a_5(1) == 1.0
    assert evaluate.ndcg_a_5(3) == pytest.approx(1 / math.log2(4))
    assert evaluate.ndcg_a_5(6) == 0.0 and evaluate.ndcg_a_5(None) == 0.0
    assert evaluate.mrr_a_10(4) == 0.25
    assert evaluate.mrr_a_10(11) == 0.0 and evaluate.mrr_a_10(None) == 0.0


def preparer(monkeypatch, classements):
    """Corpus de 25 passages ; la recherche renvoie l'ordre donné pour chaque question."""
    docs = [element(f"passage {i} " * 40, page=10 + i) for i in range(25)]
    corpus = negatifs.preparer_corpus(docs)
    monkeypatch.setattr(
        evaluate,
        "candidats",
        lambda question, corpus, base, nombre: [docs[i] for i in classements[question]],
    )
    return docs, corpus


def exemple(id, question, positif, langue="fr", famille="imprimante"):
    cle = dataset.cle_element(positif)
    return {
        "id": id,
        "question": question,
        "element": cle,
        "groupe": cle,
        "langue": langue,
        "famille": famille,
        "type": "texte",
    }


def test_evaluer_trois_configurations_sur_les_vingt_candidats(monkeypatch):
    # Q1 : positif (passage 3) au rang 4 de la recherche ; Q2 : positif hors des 20.
    docs, corpus = preparer(
        monkeypatch, {"Q1": [0, 1, 2, 3] + list(range(4, 24)), "Q2": list(range(20))}
    )
    exemples = [
        exemple("e1", "Q1", docs[3]),
        exemple("e2", "Q2", docs[24], langue="en"),
    ]
    listes = evaluate.collecter_candidats(
        exemples, corpus, base=None, suivi=lambda m: None
    )
    assert [len(documents) for _, documents in listes] == [20, 20]

    def favorise_3(question, textes):
        return [1.0 if t == docs[3].page_content else 0.0 for t in textes]

    lignes = evaluate.classer(
        listes,
        {
            "sans reranker": None,
            "reranker de base": lambda q, t: [0.0] * len(t),
            "reranker adapté": favorise_3,
        },
    )
    l1, l2 = lignes
    assert l1["recall@20"] is True and l2["recall@20"] is False
    assert l1["configurations"]["sans reranker"]["rang"] == 4
    assert (
        l1["configurations"]["reranker de base"]["rang"] == 4
    )  # égalité : ordre conservé
    assert l1["configurations"]["reranker adapté"]["ndcg@5"] == 1.0
    assert l2["configurations"]["reranker adapté"] == {
        "rang": None,
        "ndcg@5": 0.0,
        "mrr@10": 0.0,
    }


def test_quasi_doublon_du_positif_compte_comme_pertinent(monkeypatch):
    docs, corpus = preparer(monkeypatch, {"Q": [5, 0, 1] + list(range(6, 23))})
    corpus.groupes = {
        dataset.cle_element(docs[5]): dataset.cle_element(docs[4]),
        dataset.cle_element(docs[4]): dataset.cle_element(docs[4]),
    }
    listes = evaluate.collecter_candidats(
        [exemple("e", "Q", docs[4])], corpus, base=None, suivi=lambda m: None
    )
    (ligne,) = evaluate.classer(listes, {"sans reranker": None})
    assert ligne["configurations"]["sans reranker"]["rang"] == 1


def test_agreger_par_langue_et_par_famille():
    def ligne(langue, famille, rang, rappel=True):
        metriques = {
            "rang": rang,
            "ndcg@5": evaluate.ndcg_a_5(rang),
            "mrr@10": evaluate.mrr_a_10(rang),
        }
        return {
            "langue": langue,
            "famille": famille,
            "recall@20": rappel,
            "configurations": {"sans reranker": metriques},
        }

    agregat = evaluate.agreger(
        [
            ligne("fr", "imprimante", 1),
            ligne("en", "imprimante", 2),
            ligne("en", "pompe", None, False),
        ]
    )
    assert list(agregat) == ["Toutes", "fr", "en", "imprimante", "pompe"]
    assert agregat["Toutes"]["n"] == 3
    assert agregat["Toutes"]["recall@20"] == pytest.approx(2 / 3)
    assert agregat["en"]["sans reranker"]["mrr@10"] == pytest.approx(0.25)
    assert agregat["fr"]["sans reranker"]["ndcg@5"] == 1.0


def test_tableau_markdown():
    agregat = {
        "Toutes": {
            "n": 2,
            "recall@20": 0.5,
            "sans reranker": {"ndcg@5": 0.25, "mrr@10": 0.3},
            "reranker de base": {"ndcg@5": 0.5, "mrr@10": 0.5},
            "reranker adapté": {"ndcg@5": 0.75, "mrr@10": 0.8},
        }
    }
    lignes = evaluate.tableau_markdown(agregat).splitlines()
    assert lignes[0].startswith("| Groupe | n | Recall@20 (recherche) |")
    assert "nDCG@5 adapté" in lignes[0] and "MRR@10 sans" in lignes[0]
    assert lignes[2] == (
        "| Toutes | 2 | 0,500 | 0,250 | 0,500 | 0,750 | 0,300 | 0,500 | 0,800 |"
    )


def exemple_partie(id, split="test", element=None, groupe=None):
    return {
        "id": id,
        "split": split,
        "statut": "a_verifier",
        "element": element or f"el-{id}",
        "groupe": groupe or f"gr-{id}",
    }


def test_test_exclut_ce_qui_a_servi_a_l_entrainement():
    # Une régénération peut faire passer en test une page vue à l'entraînement.
    fiche = {
        "essai_technique": True,
        "vus": {"ids": ["a"], "elements": ["el-x"], "groupes": ["gr-y"]},
    }
    exemples = [
        exemple_partie("a"),
        exemple_partie("b", element="el-x"),
        exemple_partie("c", groupe="gr-y"),
        exemple_partie("d"),
        exemple_partie("e", split="train"),
    ]
    test, deja_vus = evaluate.exemples_de_test(exemples, fiche)
    assert [e["id"] for e in test] == ["d"] and deja_vus == 3


def test_version_sans_trace_des_exemples_vus_refusee():
    with pytest.raises(ValueError, match="réentraînez"):
        evaluate.exemples_de_test([], {"essai_technique": True})
