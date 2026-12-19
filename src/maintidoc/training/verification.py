"""Vérification humaine des exemples générés, dans le terminal, reprenable à tout moment.

Chaque décision est enregistrée aussitôt : quitter, fermer le terminal ou appuyer sur
Ctrl+C ne perd rien de ce qui a déjà été vérifié.
"""

import os
import webbrowser
from collections.abc import Callable
from pathlib import Path

from maintidoc import config
from maintidoc.training.dataset import ecrire_exemples, lire_exemples

ORDRE_PARTIES = {"test": 0, "val": 1, "train": 2}
LONGUEUR_PASSAGE = 1200
TOUCHES = (
    "Touches : v valider · r rejeter · q corriger la question · "
    "a corriger la réponse · i image · s passer · x quitter"
)


def ouvrir_fichier(chemin: Path) -> None:
    if hasattr(os, "startfile"):
        os.startfile(chemin)
    else:
        webbrowser.open(chemin.as_uri())


def _afficher(exemple: dict, ecrire: Callable[[str], None]) -> None:
    citation = exemple["citation"]
    # Seule cette ligne commence par « [ » : elle repère le début d'un exemple.
    ecrire(
        f"[{exemple['split']}] {exemple['id']} · {exemple['langue']} · "
        f"{exemple['type']} · {citation['fichier']} p. {citation['page']}"
    )
    ecrire(f"Question : {exemple['question']}")
    ecrire(f"Réponse courte : {exemple['reponse']}")
    ecrire(f"Citation : {citation['fichier']}, page {citation['page']}")
    passage = exemple["positif"]["texte"]
    suite = "…" if len(passage) > LONGUEUR_PASSAGE else ""
    ecrire(f"Passage : {passage[:LONGUEUR_PASSAGE]}{suite}")
    if exemple.get("image"):
        ecrire(f"Image : {exemple['image']}")
    ecrire(TOUCHES)


def verifier(
    chemin: Path,
    par: str,
    lire: Callable[[str], str] = input,
    ecrire: Callable[[str], None] = print,
    ouvrir: Callable[[Path], None] = ouvrir_fichier,
) -> dict[str, int]:
    """Présente les exemples à vérifier (test, puis val, puis train) et enregistre chaque choix."""
    par = par.strip()
    if not par:
        raise ValueError("Indiquez votre nom avec --par.")
    exemples = lire_exemples(chemin)
    a_verifier = sorted(
        (e for e in exemples if e["statut"] == "a_verifier"),
        key=lambda e: (ORDRE_PARTIES.get(e["split"], len(ORDRE_PARTIES)), e["id"]),
    )
    bilan = {"valide": 0, "rejete": 0, "passe": 0}
    ecrire(f"{len(a_verifier)} exemples à vérifier.")
    try:
        for exemple in a_verifier:
            _afficher(exemple, ecrire)
            while True:
                touche = lire("> ").strip().lower()
                if touche == "x":
                    return bilan
                if touche == "s":
                    bilan["passe"] += 1
                    break
                if touche == "i":
                    if exemple.get("image"):
                        ouvrir(config.DATA / exemple["image"])
                    else:
                        ecrire("Pas d'image pour cet exemple.")
                    continue
                if touche == "q":
                    nouvelle = lire("Nouvelle question : ").strip()
                    if not nouvelle:
                        continue
                    exemple["question"] = nouvelle
                    # La question a changé : ses négatifs sont à recalculer.
                    exemple["negatifs"] = None
                    exemple["positif"]["score_base"] = None
                    exemple["origine"] = "corrigee"
                    statut = "valide"
                elif touche == "a":
                    nouvelle = lire("Nouvelle réponse : ").strip()
                    if not nouvelle:
                        continue
                    exemple["reponse"] = nouvelle
                    exemple["origine"] = "corrigee"
                    statut = "valide"
                elif touche in ("v", "r"):
                    statut = "valide" if touche == "v" else "rejete"
                else:
                    ecrire(TOUCHES)
                    continue
                exemple["statut"] = statut
                exemple["verifie_par"] = par
                ecrire_exemples(chemin, exemples)
                bilan[statut] += 1
                break
    except (EOFError, KeyboardInterrupt):
        ecrire("Vérification interrompue : la progression est enregistrée.")
    return bilan
