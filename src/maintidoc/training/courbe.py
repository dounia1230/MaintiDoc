"""Courbe de validation par epoch, tirée de l'historique d'un Trainer (log_history).

Elle sert à choisir le nombre d'epochs : pour chaque epoch, la dernière évaluation
faite pendant cette epoch, et la perte d'entraînement moyenne des pas journalisés.
"""

import math


def _numero(epoch: float) -> int:
    # L'epoch k couvre ]k-1, k] ; l'arrondi absorbe les 2.0000000001 du Trainer.
    return max(1, math.ceil(round(epoch, 6)))


def courbe_par_epoch(historique: list[dict], cles: tuple[str, ...]) -> list[dict]:
    """Une ligne par epoch évaluée : epoch, pas, valeurs de cles et perte_train."""
    evaluations, pertes = {}, {}
    for ligne in historique:
        if "epoch" not in ligne:
            continue
        numero = _numero(ligne["epoch"])
        if any(cle in ligne for cle in cles):
            evaluations[numero] = {
                "epoch": numero,
                "epoch_exacte": ligne["epoch"],
                "pas": ligne.get("step"),
                **{cle: ligne[cle] for cle in cles if cle in ligne},
            }
        elif "loss" in ligne:
            pertes.setdefault(numero, []).append(ligne["loss"])
    courbe = []
    for numero in sorted(evaluations):
        point = evaluations[numero]
        if pertes.get(numero):
            point["perte_train"] = sum(pertes[numero]) / len(pertes[numero])
        courbe.append(point)
    return courbe
