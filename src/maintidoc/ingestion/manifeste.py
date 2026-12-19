"""Métadonnées documentaires lues dans data/documents/manifest.csv.

Chaque ligne décrit un PDF dont le nom, sans extension, vaut doc_id. Ces métadonnées
sont copiées sur chaque élément indexé ; droits_acces y décide qui peut le retrouver.
Un PDF absent du manifeste (import depuis Streamlit, par exemple) reçoit les valeurs
par défaut : il reste lisible par tous les comptes.
"""

import csv
from pathlib import Path

from maintidoc import config
from maintidoc.security.roles import ROLES

COLONNES = (
    "doc_id",
    "titre",
    "fabricant",
    "modele",
    "famille",
    "equipment_id",
    "langue",
    "version",
    "droits_acces",
    "url_source",
    "date_telechargement",
    "licence",
)
DEFAUTS = {
    "famille": "inconnue",
    "equipment_id": "",
    "version_document": "inconnue",
    "droits_acces": "technicien",
}


def chemin_manifeste() -> Path:
    return config.dossier("documents") / "manifest.csv"


def lire_manifeste(chemin: Path | None = None) -> dict[str, dict]:
    """Lignes du manifeste par doc_id ; dictionnaire vide si le fichier n'existe pas."""
    chemin = chemin or chemin_manifeste()
    if not chemin.is_file():
        return {}
    with chemin.open(encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        manquantes = [c for c in COLONNES if c not in (lecteur.fieldnames or [])]
        if manquantes:
            raise ValueError(
                f"{chemin.name} : colonnes manquantes : {', '.join(manquantes)}."
            )
        lignes = list(lecteur)
    resultat = {}
    for ligne in lignes:
        doc_id = ligne["doc_id"].strip()
        droits = ligne["droits_acces"].strip()
        if droits not in ROLES:
            raise ValueError(
                f"{chemin.name} : droits_acces inconnu pour {doc_id} : {droits!r} "
                f"(attendu : {', '.join(ROLES)})."
            )
        resultat[doc_id] = {
            cle: (valeur or "").strip() for cle, valeur in ligne.items()
        }
    return resultat


def metadonnees_document(pdf: Path, manifeste: dict[str, dict] | None = None) -> dict:
    """famille, equipment_id, version_document et droits_acces d'un PDF."""
    if manifeste is None:
        manifeste = lire_manifeste()
    ligne = manifeste.get(pdf.stem)
    if ligne is None:
        return dict(DEFAUTS)
    # « version » désigne déjà la version de l'index dans les métadonnées Qdrant.
    return {
        "famille": ligne["famille"] or DEFAUTS["famille"],
        "equipment_id": ligne["equipment_id"],
        "version_document": ligne["version"] or DEFAUTS["version_document"],
        "droits_acces": ligne["droits_acces"],
    }
