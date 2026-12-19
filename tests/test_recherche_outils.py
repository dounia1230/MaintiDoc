"""BM25 réutilisable, fusion RRF et notes du reranker de base."""

from collections import Counter

import pytest

from maintidoc.retrieval import reranker
from maintidoc.retrieval.fusion import fusion_rrf
from maintidoc.retrieval.retriever import scores_bm25


def test_scores_bm25_mot_rare_et_titre():
    termes = [
        Counter({"e02": 1, "papi": 3}),
        Counter({"papi": 1}),
        Counter({"capot": 2}),
    ]
    scores = scores_bm25({"e02", "papi"}, termes, [set(), {"papi"}, set()])
    assert scores[0] > scores[1] > 0
    assert scores[2] == 0


def test_scores_bm25_titre_ajoute_un_bonus():
    termes = [Counter({"capot": 1}), Counter({"capot": 1})]
    scores = scores_bm25({"capot"}, termes, [{"capot"}, set()])
    assert scores[0] > scores[1]


def test_fusion_rrf_favorise_les_elements_communs():
    assert fusion_rrf([["a", "b"], ["c", "a"]]) == ["a", "c", "b"]


def test_fusion_rrf_egalite_departagee_par_premiere_apparition():
    assert fusion_rrf([["x"], ["y"]], k=60) == ["x", "y"]


def test_noter_renvoie_des_probabilites_dans_l_ordre(monkeypatch):
    recu = {}

    class Faux:
        def predict(self, paires, **options):
            recu["paires"] = paires
            return [0.0, 2.0]

    monkeypatch.setattr(reranker, "modele_reranker", lambda: Faux())
    scores = reranker.noter("Code E02 ?", ["A", "B"])
    assert recu["paires"] == [("Code E02 ?", "A"), ("Code E02 ?", "B")]
    assert scores == pytest.approx([0.5, 0.8808], abs=1e-3)


def test_noter_sans_texte_ne_charge_pas_le_modele(monkeypatch):
    monkeypatch.setattr(reranker, "modele_reranker", lambda: pytest.fail("chargé"))
    assert reranker.noter("q", []) == []


@pytest.mark.parametrize("cuda, attendu", [(True, "cuda"), (False, "cpu")])
def test_reranker_sur_gpu_quand_il_est_disponible(monkeypatch, cuda, attendu):
    import sentence_transformers
    import torch

    recu = {}

    def faux_cross_encoder(nom, **options):
        recu.update(options, nom=nom)
        return "modèle"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", faux_cross_encoder)
    assert reranker.modele_reranker.__wrapped__() == "modèle"
    assert recu["device"] == attendu and recu["max_length"] == 512
