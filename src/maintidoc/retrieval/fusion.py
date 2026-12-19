"""Fusion de classements par Reciprocal Rank Fusion (RRF)."""


def fusion_rrf(classements: list[list[str]], k: int = 60) -> list[str]:
    """Fusionne des classements d'identifiants : chaque rang apporte 1 / (k + rang).

    À score égal, l'ordre de première apparition est conservé.
    """
    scores: dict[str, float] = {}
    for classement in classements:
        for rang, identifiant in enumerate(classement, start=1):
            scores[identifiant] = scores.get(identifiant, 0.0) + 1 / (k + rang)
    # Le tri de Python est stable : les égalités gardent l'ordre d'insertion.
    return sorted(scores, key=lambda identifiant: -scores[identifiant])
