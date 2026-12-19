"""Perte par groupe : softmax sur le positif et ses négatifs, en un seul passage."""

import math

import pytest
import torch

from maintidoc.training.perte import PerteParGroupe


class FauxCrossEncoder:
    device = torch.device("cpu")

    def __init__(self):
        self.appels = []

    def preprocess(self, paires, prompt=None, task=None):
        self.appels.append(list(paires))
        return {"paires": list(paires)}

    def __call__(self, jetons):
        notes = [2.0 if texte.startswith("P") else 0.0 for _, texte in jetons["paires"]]
        return {"scores": torch.tensor(notes, requires_grad=True).view(-1, 1)}


def test_perte_par_groupe_un_seul_passage_et_entropie_croisee():
    modele = FauxCrossEncoder()
    perte = PerteParGroupe(modele, taille_passage=5)
    entrees = [["q1", "q2"], ["P1", "P2"]] + [
        [f"N1-{i}", f"N2-{i}"] for i in range(1, 8)
    ]
    valeur = perte(entrees, labels=None)
    paires = [p for appel in modele.appels for p in appel]
    assert [len(appel) for appel in modele.appels] == [5, 5, 5, 1]
    assert paires[:2] == [("q1", "P1"), ("q1", "N1-1")]
    assert paires[8:10] == [("q2", "P2"), ("q2", "N2-1")]
    assert valeur.item() == pytest.approx(math.log(math.exp(2) + 7) - 2, rel=1e-5)
    assert perte.get_config_dict() == {"taille_passage": 5}
