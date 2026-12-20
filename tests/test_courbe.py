"""Courbe de validation par epoch, tirée de l'historique du Trainer."""

from maintidoc.training.courbe import courbe_par_epoch

HISTORIQUE = [
    {"loss": 2.0, "epoch": 0.3, "step": 3},
    {"eval_loss": 1.5, "eval_val_mrr@10": 0.4, "epoch": 0.5, "step": 5},
    {"loss": 1.0, "epoch": 0.9, "step": 9},
    {"eval_loss": 1.2, "eval_val_mrr@10": 0.5, "epoch": 0.99, "step": 10},
    {"loss": 0.6, "epoch": 1.5, "step": 15},
    # Le Trainer note parfois 2.0000000001 pour la fin de la deuxième epoch.
    {"eval_loss": 1.3, "eval_val_mrr@10": 0.45, "epoch": 2.0000000001, "step": 20},
    {"train_runtime": 100.0, "epoch": 2.0, "step": 20},
]


def test_derniere_evaluation_de_chaque_epoch_et_perte_train_moyenne():
    assert courbe_par_epoch(HISTORIQUE, ("eval_loss", "eval_val_mrr@10")) == [
        {
            "epoch": 1,
            "epoch_exacte": 0.99,
            "pas": 10,
            "eval_loss": 1.2,
            "eval_val_mrr@10": 0.5,
            "perte_train": 1.5,
        },
        {
            "epoch": 2,
            "epoch_exacte": 2.0000000001,
            "pas": 20,
            "eval_loss": 1.3,
            "eval_val_mrr@10": 0.45,
            "perte_train": 0.6,
        },
    ]


def test_historique_vide_ou_sans_evaluation():
    assert courbe_par_epoch([], ("eval_loss",)) == []
    assert courbe_par_epoch([{"loss": 1.0, "epoch": 0.5}], ("eval_loss",)) == []
