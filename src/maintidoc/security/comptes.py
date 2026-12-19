"""Comptes de démonstration : rôle, sites et empreinte SHA-256 de la clé d'accès.

Les clés ne sont affichées qu'une fois, à la création ; le fichier n'en garde que
l'empreinte. Lancement : uv run maintidoc-comptes init [--remplacer]
"""

import argparse
import hashlib
import hmac
import json
import secrets
from pathlib import Path

from maintidoc import config

COMPTES_DEMO = (
    ("tech.casa", "technicien", ("CASA",)),
    ("tech.rabat", "technicien", ("RABAT",)),
    ("lecteur.casa", "lecteur", ("CASA",)),
)


def chemin_comptes() -> Path:
    return config.DATA / "securite" / "comptes.json"


def hacher(cle: str) -> str:
    return hashlib.sha256(cle.encode()).hexdigest()


def charger_comptes() -> dict[str, dict]:
    """Comptes par identifiant ; FileNotFoundError si aucun compte n'a été créé."""
    return json.loads(chemin_comptes().read_text(encoding="utf-8"))


def _public(identifiant: str, fiche: dict) -> dict:
    return {
        "identifiant": identifiant,
        "role": fiche["role"],
        "sites": list(fiche["sites"]),
    }


def compte(identifiant: str) -> dict | None:
    fiche = charger_comptes().get(identifiant)
    return _public(identifiant, fiche) if fiche else None


def compte_par_cle(cle: str) -> dict | None:
    if not cle:
        return None
    empreinte = hacher(cle)
    trouve = None
    # Toutes les comparaisons sont faites, à temps constant.
    for identifiant, fiche in charger_comptes().items():
        if hmac.compare_digest(empreinte, fiche["cle_sha256"]):
            trouve = _public(identifiant, fiche)
    return trouve


def creer_comptes_demo(remplacer: bool = False) -> dict[str, str]:
    """Crée les trois comptes de démonstration et renvoie leurs clés en clair."""
    chemin = chemin_comptes()
    if chemin.exists() and not remplacer:
        raise FileExistsError(
            f"{chemin} existe déjà : relancez avec --remplacer pour changer les clés."
        )
    cles = {identifiant: secrets.token_urlsafe(24) for identifiant, *_ in COMPTES_DEMO}
    fiches = {
        identifiant: {
            "role": role,
            "sites": list(sites),
            "cle_sha256": hacher(cles[identifiant]),
        }
        for identifiant, role, sites in COMPTES_DEMO
    }
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        json.dumps(fiches, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return cles


def main(argv: list[str] | None = None) -> None:
    analyse = argparse.ArgumentParser(
        prog="maintidoc-comptes", description="Comptes de démonstration de MAINTiDOC."
    )
    commandes = analyse.add_subparsers(dest="commande", required=True)
    init = commandes.add_parser("init", help="crée les trois comptes de démonstration")
    init.add_argument(
        "--remplacer", action="store_true", help="remplace les comptes et leurs clés"
    )
    options = analyse.parse_args(argv)
    try:
        cles = creer_comptes_demo(remplacer=options.remplacer)
    except FileExistsError as erreur:
        analyse.exit(1, f"{erreur}\n")
    for identifiant, role, sites in COMPTES_DEMO:
        print(f"{identifiant} ({role}, {', '.join(sites)}) : {cles[identifiant]}")
    print(f"Comptes enregistrés dans {chemin_comptes()}.")
    print("Conservez ces clés : elles ne seront plus affichées.")


if __name__ == "__main__":
    main()
