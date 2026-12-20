"""Fine-tuning du reranker : sélection des exemples, versions, réglages et traçabilité."""

import json
import types

import numpy
import pytest

from aides_dataset import element
from maintidoc import config
from maintidoc.training import dataset, train

PROPRE = {"commit": "c" * 40, "arbre_modifie": False}


@pytest.fixture(autouse=True)
def depot_propre(monkeypatch):
    monkeypatch.setattr(train, "etat_depot", lambda: dict(PROPRE))


def ex(id, split="train", statut="valide", negs=7):
    return {
        "id": id,
        "split": split,
        "statut": statut,
        "langue": "fr",
        "famille": "imprimante",
        "question": f"Question {id} ?",
        "element": f"el-{id}",
        "groupe": f"gr-{id}",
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


def test_echantillons_de_validation_vingt_candidats_de_la_recherche():
    # Même protocole que le test : les candidats réels de la recherche, positif non forcé.
    docs = [element(f"passage {i} " * 10, page=10 + i) for i in range(4)]
    listes = [
        (
            {
                "question": "Q1 ?",
                "positif": {"texte": "Positif 1"},
                "pertinents": {dataset.cle_element(docs[2])},
            },
            docs,
        ),
        (
            {
                "question": "Q2 ?",
                "positif": {"texte": "Positif absent"},
                "pertinents": {"absent"},
            },
            docs[:2],
        ),
    ]
    assert train.echantillons_validation(listes) == [
        {
            "query": "Q1 ?",
            "positive": [docs[2].page_content],
            "documents": [d.page_content for d in docs],
        },
        {
            "query": "Q2 ?",
            "positive": ["Positif absent"],
            "documents": [docs[0].page_content, docs[1].page_content],
        },
    ]


def test_validation_compte_zero_si_le_positif_manque():
    class FauxModele:
        model_card_data = types.SimpleNamespace(
            set_evaluation_metrics=lambda *args, **kwargs: None
        )

        def predict(self, paires, **kwargs):
            return numpy.array([1.0 if "bon" in doc else 0.0 for _, doc in paires])

    echantillons = [
        {"query": "q1", "positive": ["bon"], "documents": ["x", "bon", "y"]},
        {"query": "q2", "positive": ["bon absent"], "documents": ["x", "y"]},
    ]
    mesures = train.evaluateur_validation(echantillons)(FauxModele())
    # q1 : pertinent classé premier ; q2 : absent des candidats, il compte 0.
    assert mesures["val_mrr@10"] == pytest.approx(0.5)
    assert train.METRIQUE == "eval_val_mrr@10"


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
    assert args["metric_for_best_model"] == "eval_val_mrr@10"
    assert args["report_to"] == "none"


def test_pas_max_arrete_l_essai_et_cale_les_evaluations(tmp_path, monkeypatch):
    monkeypatch.setattr(train.importlib.util, "find_spec", lambda nom: None)
    args = train.arguments(train.Reglages(pas_max=20), tmp_path, etapes_par_epoch=30)
    assert args["max_steps"] == 20
    # Trois évaluations dans les 20 pas, et non tous les 10 pas d'une epoch de 30.
    assert args["eval_steps"] == 6 and args["save_steps"] == 6
    sans_limite = train.arguments(train.Reglages(), tmp_path, etapes_par_epoch=30)
    assert sans_limite["max_steps"] == -1


def test_mlflow_branche_s_il_est_installe(tmp_path, monkeypatch):
    monkeypatch.setattr(train.importlib.util, "find_spec", lambda nom: object())
    args = train.arguments(train.Reglages(), tmp_path, etapes_par_epoch=30)
    assert args["report_to"] == ["mlflow"]


def faux_candidats(exemples):
    return [
        (
            {**e, "pertinents": {e["element"]}},
            [element(e["positif"]["texte"], page=50)],
        )
        for e in exemples
    ]


def test_entrainer_versionne_modele_reglages_et_empreinte(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    recu = {}

    def faux_lancement(colonnes, validation, args, reglages, sortie, colonnes_val):
        recu.update(
            colonnes=colonnes,
            validation=validation,
            args=args,
            colonnes_val=colonnes_val,
        )
        (sortie / "modele").mkdir(parents=True)
        return {
            "score_val_initial": 0.6,
            "meilleur_score": 0.8,
            "meilleure_etape": 20,
            "historique": [
                {"loss": 1.0, "epoch": 0.5, "step": 1},
                {"eval_loss": 0.9, "eval_val_mrr@10": 0.8, "epoch": 1.0, "step": 2},
            ],
        }

    monkeypatch.setattr(train, "_lancer", faux_lancement)
    exemples = [ex(f"t{i}") for i in range(3)] + [ex("v", "val"), ex("x", "test")]
    exemples.append(ex("q", statut="a_verifier"))
    sortie = train.entrainer(
        exemples, faux_candidats, essai_technique=True, suivi=lambda m: None
    )
    assert sortie == config.dossier("modeles") / "reranker" / "essai-technique-001"
    fiche = json.loads((sortie / "entrainement.json").read_text(encoding="utf-8"))
    assert (
        fiche["version"] == "essai-technique-001" and fiche["essai_technique"] is True
    )
    assert fiche["modele_de_base"] == config.RERANKER_MODEL
    assert fiche["exemples"] == {"train": 4, "val": 1, "test": 1, "ignores": 0}
    vus = [e for e in exemples if e["split"] in ("train", "val")]
    assert fiche["empreinte"] == train.empreinte(vus)
    assert fiche["empreinte_test"] == train.empreinte([exemples[4]])
    # Ce qui a servi à l'entraînement ou au choix du point ne doit jamais être testé.
    assert fiche["vus"] == {
        "ids": sorted(e["id"] for e in vus),
        "elements": sorted(e["element"] for e in vus),
        "groupes": sorted(e["groupe"] for e in vus),
    }
    assert fiche["reglages"]["taux"] == 2e-5
    assert fiche["meilleur_score"] == 0.8 and fiche["depasse_la_base"] is True
    assert len(recu["colonnes"]["query"]) == 4
    assert recu["validation"] == [
        {
            "query": "Question v ?",
            "positive": ["Positif v"],
            "documents": ["Positif v"],
        }
    ]
    # La perte de validation se calcule sur les mêmes groupes que l'entraînement.
    assert recu["colonnes_val"]["query"] == ["Question v ?"]
    assert recu["args"]["per_device_eval_batch_size"] == 4
    assert fiche["courbe_par_epoch"] == [
        {
            "epoch": 1,
            "epoch_exacte": 1.0,
            "pas": 2,
            "eval_loss": 0.9,
            "eval_val_mrr@10": 0.8,
            "perte_train": 1.0,
        }
    ]
    assert fiche["duree_minutes"] >= 0


def test_entrainer_signale_si_aucun_point_ne_depasse_la_base(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(
        train,
        "_lancer",
        lambda *args: {"score_val_initial": 0.7, "meilleur_score": 0.7},
    )
    messages = []
    sortie = train.entrainer(
        [ex("t"), ex("v", "val")], faux_candidats, suivi=messages.append
    )
    fiche = json.loads((sortie / "entrainement.json").read_text(encoding="utf-8"))
    assert fiche["depasse_la_base"] is False
    assert any("modèle de base" in m for m in messages)


def test_entrainer_collecte_la_validation_avant_de_creer_la_version(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pytest.raises(ValueError, match="validation"):
        train.entrainer(
            [ex("t"), ex("v", "val")], lambda exemples: [], suivi=lambda m: None
        )
    assert not train.dossier_versions().exists()


def test_meilleur_point_copie_depuis_le_disque(tmp_path):
    # Si le Trainer n'a pas pu recharger le meilleur point, la mémoire contient le
    # dernier : on copie donc le point retenu, tel qu'il est sur le disque.
    point = tmp_path / "points" / "checkpoint-36"
    point.mkdir(parents=True)
    fichiers = ["config.json", "model.safetensors", "modules.json", "tokenizer.json"]
    for nom in fichiers + ["trainer_state.json", "training_args.bin"]:
        (point / nom).write_text(nom, encoding="utf-8")
    assert train.conserver_meilleur_point(str(point), tmp_path) == 36
    assert sorted(p.name for p in (tmp_path / "modele").iterdir()) == fichiers
    with pytest.raises(RuntimeError, match="point"):
        train.conserver_meilleur_point(None, tmp_path / "autre")


def test_entrainer_sans_exemple_valide_message_clair(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pytest.raises(ValueError, match="essai-technique"):
        train.entrainer(
            [ex("a", statut="a_verifier")], faux_candidats, suivi=lambda m: None
        )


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


def test_vrai_entrainement_refuse_sur_un_arbre_modifie(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(
        train, "etat_depot", lambda: {"commit": "c" * 40, "arbre_modifie": True}
    )
    with pytest.raises(ValueError, match="commit"):
        train.entrainer([ex("t"), ex("v", "val")], faux_candidats, suivi=lambda m: None)
    assert not train.dossier_versions().exists()


def test_etat_git_fige_au_lancement(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    etats = iter(
        [
            {"commit": "avant", "arbre_modifie": True},
            {"commit": "apres", "arbre_modifie": False},
        ]
    )
    monkeypatch.setattr(train, "etat_depot", lambda: next(etats))
    monkeypatch.setattr(
        train,
        "_lancer",
        lambda *args: {"score_val_initial": 0.5, "meilleur_score": 0.6},
    )
    sortie = train.entrainer(
        [ex("t"), ex("v", "val")],
        faux_candidats,
        essai_technique=True,
        suivi=lambda m: None,
    )
    fiche = json.loads((sortie / "entrainement.json").read_text(encoding="utf-8"))
    # Un commit fait pendant l'entraînement ne doit pas réécrire la provenance.
    assert (fiche["commit"], fiche["arbre_modifie"]) == ("avant", True)
