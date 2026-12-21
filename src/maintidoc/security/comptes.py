"""Comptes de MAINTiDOC en SQLite : rôle, sites et empreinte SHA-256 de la clé d'accès.

Les clés ne sont affichées qu'une fois, à la création ; la base n'en garde que
l'empreinte. Un compte peut aussi avoir des clés liées à un canal de messagerie
(security.liaisons). Lancement : uv run maintidoc-comptes init [--remplacer]
"""

import argparse
import hashlib
import hmac
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path

from maintidoc import config
from maintidoc.security.roles import NIVEAUX, ROLES

COMPTES_DEMO = (
    ("tech.casa", "technicien", ("CASA",)),
    ("tech.rabat", "technicien", ("RABAT",)),
    ("chef.casa", "chef_equipe", ("CASA",)),
    ("admin", "admin", ("CASA", "RABAT")),
)
LISTE_ROLES = ", ".join(f"'{role}'" for role in ROLES)
SCHEMA = f"""
CREATE TABLE roles (
    nom TEXT PRIMARY KEY,
    niveau INTEGER NOT NULL UNIQUE
);
CREATE TABLE utilisateurs (
    identifiant TEXT PRIMARY KEY,
    role TEXT NOT NULL REFERENCES roles(nom) CHECK (role IN ({LISTE_ROLES})),
    sites TEXT NOT NULL,
    cle_sha256 TEXT NOT NULL UNIQUE
);
"""

# Liaisons à un canal (Telegram ou Discord) : créées à la demande dans une base existante.
TABLES_LIAISON = """
CREATE TABLE IF NOT EXISTS codes_liaison (
    code_sha256 TEXT PRIMARY KEY,
    identifiant TEXT NOT NULL REFERENCES utilisateurs(identifiant),
    expire_le TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cles_liaison (
    cle_sha256 TEXT PRIMARY KEY,
    identifiant TEXT NOT NULL REFERENCES utilisateurs(identifiant),
    canal TEXT NOT NULL,
    cree_le TEXT NOT NULL
);
"""


def chemin_comptes() -> Path:
    return config.DATA / "securite" / "comptes.sqlite"


def hacher(cle: str) -> str:
    return hashlib.sha256(cle.encode()).hexdigest()


def ouvrir() -> sqlite3.Connection:
    """Connexion à la base existante ; FileNotFoundError si aucun compte n'a été créé."""
    chemin = chemin_comptes()
    if not chemin.is_file():
        raise FileNotFoundError(chemin)
    conn = sqlite3.connect(chemin)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(TABLES_LIAISON)
    return conn


def _public(identifiant: str, role: str, sites: str) -> dict:
    return {"identifiant": identifiant, "role": role, "sites": sites.split(",")}


def compte(identifiant: str) -> dict | None:
    with closing(ouvrir()) as conn:
        ligne = conn.execute(
            "SELECT identifiant, role, sites FROM utilisateurs WHERE identifiant = ?",
            (identifiant,),
        ).fetchone()
    return _public(*ligne) if ligne else None


def compte_par_cle(cle: str) -> dict | None:
    if not cle:
        return None
    empreinte = hacher(cle)
    with closing(ouvrir()) as conn:
        lignes = conn.execute(
            "SELECT identifiant, role, sites, cle_sha256 FROM utilisateurs "
            "UNION ALL SELECT u.identifiant, u.role, u.sites, l.cle_sha256 "
            "FROM cles_liaison l JOIN utilisateurs u USING (identifiant)"
        ).fetchall()
    trouve = None
    # Toutes les comparaisons sont faites, à temps constant.
    for identifiant, role, sites, attendue in lignes:
        if hmac.compare_digest(empreinte, attendue):
            trouve = _public(identifiant, role, sites)
    return trouve


def creer_comptes_demo(remplacer: bool = False) -> dict[str, str]:
    """Crée les comptes de démonstration et renvoie leurs clés en clair."""
    chemin = chemin_comptes()
    if chemin.exists() and not remplacer:
        raise FileExistsError(
            f"{chemin} existe déjà : relancez avec --remplacer pour changer les clés."
        )
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.unlink(missing_ok=True)
    cles = {identifiant: secrets.token_urlsafe(24) for identifiant, *_ in COMPTES_DEMO}
    with closing(sqlite3.connect(chemin)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO roles VALUES (?, ?)", NIVEAUX.items())
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executemany(
            "INSERT INTO utilisateurs VALUES (?, ?, ?, ?)",
            [
                (identifiant, role, ",".join(sites), hacher(cles[identifiant]))
                for identifiant, role, sites in COMPTES_DEMO
            ],
        )
    return cles


def main(argv: list[str] | None = None) -> None:
    analyse = argparse.ArgumentParser(
        prog="maintidoc-comptes", description="Comptes de démonstration de MAINTiDOC."
    )
    commandes = analyse.add_subparsers(dest="commande", required=True)
    init = commandes.add_parser("init", help="crée les comptes de démonstration")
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
