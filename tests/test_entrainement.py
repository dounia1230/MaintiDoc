"""Fine-tuning du reranker : sélection des exemples, versions, réglages et traçabilité."""

import json

import pytest

from maintidoc import config
from maintidoc.training import train


def ex(id, split="train", statut="valide", negs=7):
    return {
        "id": id,
        "split": split,
        "statut": statut,
        "langue": "fr",
        "famille": "imprimante",
        "question": f"Question {id} ?",
        "positif": {"texte": f"Positif {id}", "score_base": 0.9},
        "negatifs": None
        if negs is None
        else [{"texte": f"N{id}-{i}", "rang": 4 + i} for i in range(negs)],
    }


def test_seuls_les_exemples_valides_hors_essai_technique():
    exemples = [ex("a"), ex("b", statut="a_verifier"), ex("c", statut="rejete")]
    assert [e["id"] for e in train.exemples_par_partie(exemples, False)["train"]] == [
        "a"
    ]
    essai = train.exemples_par_partie(exemples, True)
    assert [e["id"] for e in essai["train"]] == ["a", "b"]
    assert set(essai) == {"train", "val", "test"}


def test_empreinte_stable_et_sensible_au_contenu():
    a, b = ex("a"), ex("b")
    assert train.empreinte([a, b]) == train.empreinte([b, a])
    modifie = ex("a")
    modifie["question"] = "Autre question ?"
    assert train.empreinte([modifie, b]) != train.empreinte([a, b])
    assert len(train.empreinte([a])) == 64


def test_colonnes_une_question_un_positif_sept_negatifs():
    colonnes, ignores = train.colonnes_entrainement([ex("a"), ex("b", negs=5)])
    assert ignores == 1
    assert list(colonnes) == ["query", "positive"] + [
        f"negative_{i}" for i in range(1, 8)
    ]
    assert colonnes["query"] == ["Question a ?"]
    assert colonnes["positive"] == ["Positif a"]
    assert colonnes["negative_7"] == ["Na-6"]


def test_echantillons_de_validation_positif_et_negatifs():
    (echantillon,) = train.echantillons_validation(
        [ex("v", "val"), ex("w", "val", negs=0)]
    )
    assert echantillon == {
        "query": "Question v ?",
        "positive": ["Positif v"],
        "negative": [f"Nv-{i}" for i in range(7)],
    }


def test_versions_numerotees_et_etiquetees(tmp_path):
    assert (
        train.prochaine_version(tmp_path, essai_technique=True) == "essai-technique-001"
    )
    (tmp_path / "essai-technique-001").mkdir()
    (tmp_path / "reranker-001").mkdir()
    assert (
        train.prochaine_version(tmp_path, essai_technique=True) == "essai-technique-002"
    )
    assert train.prochaine_version(tmp_path, essai_technique=False) == "reranker-002"


def test_reglages_memoire_et_selection_du_meilleur(tmp_path, monkeypatch):
    monkeypatch.setattr(train.importlib.util, "find_spec", lambda nom: None)
    args = train.arguments(train.Reglages(), tmp_path, etapes_par_epoch=30)
    assert args["optim"] == "adamw_bnb_8bit"
    assert args["bf16"] is True and args["gradient_checkpointing"] is True
    assert args["learning_rate"] == 2e-5 and args["num_train_epochs"] == 2
    assert args["per_device_train_batch_size"] == 4
    assert args["gradient_accumulation_steps"] == 4
    assert args["eval_strategy"] == "steps" and args["eval_steps"] == 10
    assert args["save_steps"] == args["eval_steps"]
    assert args["load_best_model_at_end"] is True
    assert args["metric_for_best_model"] == "eval_val_ndcg@10"
    assert args["report_to"] == "none"


def test_mlflow_branche_s_il_est_installe(tmp_path, monkeypatch):
    monkeypatch.setattr(train.importlib.util, "find_spec", lambda nom: object())
    args = train.arguments(train.Reglages(), tmp_path, etapes_par_epoch=30)
    assert args["report_to"] == ["mlflow"]


def test_entrainer_versionne_modele_reglages_et_empreinte(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    recu = {}

    def faux_lancement(colonnes, validation, args, reglages, sortie):
        recu.update(colonnes=colonnes, validation=validation, args=args)
        (sortie / "modele").mkdir(parents=True)
        return {"meilleur_score": 0.8, "meilleure_etape": 20, "historique": []}

    monkeypatch.setattr(train, "_lancer", faux_lancement)
    exemples = [ex(f"t{i}") for i in range(3)] + [ex("v", "val"), ex("x", "test")]
    exemples.append(ex("q", statut="a_verifier"))
    sortie = train.entrainer(exemples, essai_technique=True, suivi=lambda m: None)
    assert sortie == config.dossier("modeles") / "reranker" / "essai-technique-001"
    fiche = json.loads((sortie / "entrainement.json").read_text(encoding="utf-8"))
    assert (
        fiche["version"] == "essai-technique-001" and fiche["essai_technique"] is True
    )
    assert fiche["modele_de_base"] == config.RERANKER_MODEL
    assert fiche["exemples"] == {"train": 4, "val": 1, "test": 1, "ignores": 0}
    assert fiche["empreinte"] == train.empreinte(
        [e for e in exemples if e["split"] in ("train", "val")]
    )
    assert fiche["reglages"]["taux"] == 2e-5
    assert fiche["meilleur_score"] == 0.8
    assert len(recu["colonnes"]["query"]) == 4 and len(recu["validation"]) == 1


def test_entrainer_sans_exemple_valide_message_clair(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pytest.raises(ValueError, match="essai-technique"):
        train.entrainer([ex("a", statut="a_verifier")], suivi=lambda m: None)


def test_plongements_du_vocabulaire_geles():
    import torch

    class Petit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Module()
            self.embeddings.word_embeddings = torch.nn.Embedding(100, 4)
            self.couche = torch.nn.Linear(4, 4)

    modele = Petit()
    entraines, total = train.geler_plongements(modele)
    assert modele.embeddings.word_embeddings.weight.requires_grad is False
    assert modele.couche.weight.requires_grad is True
    assert (entraines, total) == (4 * 4 + 4, 100 * 4 + 4 * 4 + 4)


def test_aucun_noyau_telecharge_depuis_le_hub():
    import os

    # Le paquet kernels, tiré par transformers, chargerait du code distant non vérifié.
    assert os.environ.get("USE_HUB_KERNELS") == "NO"
