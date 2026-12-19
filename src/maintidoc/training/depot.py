"""État du dépôt Git enregistré avec chaque entraînement (traçabilité, L2.4).

Un vrai entraînement part d'un arbre de travail propre : le commit enregistré décrit
alors exactement le code qui a produit le modèle. Un essai technique peut partir d'un
arbre modifié ; l'indicateur arbre_modifie le signale dans sa fiche.
"""

import subprocess
from pathlib import Path


def _git(dossier: Path, *arguments: str) -> str | None:
    try:
        resultat = subprocess.run(
            ["git", "-C", str(dossier), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return resultat.stdout


def etat_depot(dossier: Path | None = None) -> dict:
    """Commit courant et modifications non commitées ; None si l'état est inconnu."""
    dossier = dossier or Path(__file__).resolve().parent
    commit = _git(dossier, "rev-parse", "HEAD")
    statut = _git(dossier, "status", "--porcelain")
    if commit is None or statut is None:
        return {"commit": None, "arbre_modifie": None}
    return {"commit": commit.strip(), "arbre_modifie": bool(statut.strip())}


def exiger_propre(etat: dict, essai_technique: bool) -> None:
    """Refuse un vrai entraînement dont le code ne serait pas retrouvable par son commit."""
    if essai_technique:
        return
    if etat["arbre_modifie"] is None:
        raise ValueError(
            "État Git inconnu : un vrai entraînement doit partir d'un clone du dépôt "
            "(ou lancez un essai technique)."
        )
    if etat["arbre_modifie"]:
        raise ValueError(
            "L'arbre de travail a des modifications non commitées (git status) : "
            "commitez-les avant un vrai entraînement, pour que le modèle reste "
            "traçable (ou lancez un essai technique)."
        )
