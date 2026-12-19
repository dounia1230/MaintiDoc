"""Reranker de base : notes de pertinence question-passage entre 0 et 1."""

import math
from functools import cache

from maintidoc.config import RERANKER_MODEL


@cache
def modele_reranker():
    # Imports lourds, chargés seulement quand un reranking est demandé.
    import torch
    from sentence_transformers import CrossEncoder

    # Le GPU NVIDIA est utilisé s'il est présent ; sinon, le CPU suffit (plus lent).
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(RERANKER_MODEL, max_length=512, device=peripherique)


def noter(question: str, textes: list[str]) -> list[float]:
    """Notes du reranker dans l'ordre des textes, après sigmoïde des logits."""
    if not textes:
        return []
    import torch

    # Les logits bruts sont demandés puis normalisés ici, quelle que soit
    # l'activation par défaut de la version installée.
    logits = modele_reranker().predict(
        [(question, texte) for texte in textes],
        batch_size=16,
        activation_fn=torch.nn.Identity(),
    )
    return [1 / (1 + math.exp(-float(logit))) for logit in logits]
