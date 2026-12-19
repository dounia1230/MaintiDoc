"""Reranker de base : notes de pertinence question-passage entre 0 et 1."""

import math
from functools import cache

from maintidoc.config import RERANKER_MODEL


@cache
def modele_reranker():
    # Import lourd, chargé seulement quand un reranking est demandé.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")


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
