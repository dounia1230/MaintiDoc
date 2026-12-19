"""Base SQLite du service de maintenance simulé : équipements, interventions, tickets.

La base est créée depuis la graine versionnée data/maintenance/parc_demo.json au
premier usage ; elle n'est pas versionnée. Un brouillon approuvé donne au plus un
ticket : la colonne brouillon est unique.
"""

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from maintidoc import config

SCHEMA = """
CREATE TABLE equipements (
    id TEXT PRIMARY KEY,
    famille TEXT NOT NULL,
    modele TEXT NOT NULL,
    numero_serie TEXT NOT NULL,
    site TEXT NOT NULL,
    mise_en_service TEXT NOT NULL
);
CREATE TABLE interventions (
    equipement TEXT NOT NULL REFERENCES equipements(id),
    date TEXT NOT NULL,
    type TEXT NOT NULL,
    resume TEXT NOT NULL,
    intervenant TEXT NOT NULL
);
CREATE TABLE tickets (
    numero INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    equipement TEXT NOT NULL REFERENCES equipements(id),
    titre TEXT NOT NULL,
    description TEXT NOT NULL,
    statut TEXT NOT NULL,
    cree_par TEXT NOT NULL,
    cree_le TEXT NOT NULL,
    brouillon TEXT UNIQUE
);
"""
COLONNES_TICKET = "id, equipement, titre, description, statut, cree_par, cree_le"
# Deux premiers appels simultanés ne doivent pas construire la base en même temps.
VERROU_INITIALISATION = threading.Lock()


def chemin_base() -> Path:
    return config.DATA / "maintenance" / "maintenance.sqlite"


def chemin_graine() -> Path:
    return config.DATA / "maintenance" / "parc_demo.json"


def _ouvrir(chemin: Path) -> sqlite3.Connection:
    # Transactions explicites : BEGIN IMMEDIATE sérialise les créations concurrentes.
    conn = sqlite3.connect(chemin, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialiser(reinitialiser: bool = False) -> Path:
    """Crée la base depuis la graine si elle manque, ou la recrée sur demande."""
    chemin = chemin_base()
    if chemin.exists() and not reinitialiser:
        return chemin
    with VERROU_INITIALISATION:
        if chemin.exists() and not reinitialiser:
            return chemin
        _construire(chemin)
    return chemin


def _construire(chemin: Path) -> None:
    graine_chemin = chemin_graine()
    if not graine_chemin.is_file():
        raise FileNotFoundError(f"Graine du parc absente : {graine_chemin}")
    graine = json.loads(graine_chemin.read_text(encoding="utf-8"))
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.unlink(missing_ok=True)
    conn = _ouvrir(chemin)
    try:
        conn.executescript(SCHEMA)
        conn.execute("BEGIN")
        conn.executemany(
            "INSERT INTO equipements VALUES "
            "(:id, :famille, :modele, :numero_serie, :site, :mise_en_service)",
            graine["equipements"],
        )
        conn.executemany(
            "INSERT INTO interventions VALUES "
            "(:equipement, :date, :type, :resume, :intervenant)",
            graine["interventions"],
        )
        conn.executemany(
            "INSERT INTO tickets (numero, id, equipement, titre, description, statut, "
            "cree_par, cree_le) VALUES (:numero, :id, :equipement, :titre, "
            ":description, :statut, :cree_par, :cree_le)",
            [
                {**ticket, "numero": int(ticket["id"].removeprefix("T-"))}
                for ticket in graine["tickets"]
            ],
        )
        conn.execute("COMMIT")
    finally:
        conn.close()


@contextmanager
def connexion() -> Iterator[sqlite3.Connection]:
    """Connexion fermée en sortie de bloc (un fichier ouvert reste verrouillé sous Windows)."""
    conn = _ouvrir(initialiser())
    try:
        yield conn
    finally:
        conn.close()


def equipement(conn: sqlite3.Connection, equipement_id: str) -> dict | None:
    ligne = conn.execute(
        "SELECT * FROM equipements WHERE id = ?", (equipement_id,)
    ).fetchone()
    return dict(ligne) if ligne else None


def interventions(conn: sqlite3.Connection, equipement_id: str) -> list[dict]:
    lignes = conn.execute(
        "SELECT date, type, resume, intervenant FROM interventions "
        "WHERE equipement = ? ORDER BY date DESC",
        (equipement_id,),
    )
    return [dict(ligne) for ligne in lignes]


def tickets_ouverts(conn: sqlite3.Connection, equipement_id: str) -> list[dict]:
    lignes = conn.execute(
        f"SELECT {COLONNES_TICKET} FROM tickets "
        "WHERE equipement = ? AND statut = 'ouvert' ORDER BY numero",
        (equipement_id,),
    )
    return [dict(ligne) for ligne in lignes]


def ticket_par_brouillon(conn: sqlite3.Connection, brouillon: str) -> dict | None:
    ligne = conn.execute(
        f"SELECT {COLONNES_TICKET} FROM tickets WHERE brouillon = ?", (brouillon,)
    ).fetchone()
    return dict(ligne) if ligne else None


def inserer_ticket(
    conn: sqlite3.Connection,
    equipement: str,
    titre: str,
    description: str,
    cree_par: str,
    brouillon: str,
) -> dict:
    """Ticket ouvert suivant ; sqlite3.IntegrityError si le brouillon a déjà servi."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        numero = conn.execute(
            "SELECT COALESCE(MAX(numero), 0) + 1 FROM tickets"
        ).fetchone()[0]
        ticket = {
            "id": f"T-{numero:04d}",
            "equipement": equipement,
            "titre": titre,
            "description": description,
            "statut": "ouvert",
            "cree_par": cree_par,
            "cree_le": datetime.now().isoformat(timespec="seconds"),
        }
        conn.execute(
            "INSERT INTO tickets (numero, id, equipement, titre, description, statut, "
            "cree_par, cree_le, brouillon) VALUES (:numero, :id, :equipement, :titre, "
            ":description, :statut, :cree_par, :cree_le, :brouillon)",
            {**ticket, "numero": numero, "brouillon": brouillon},
        )
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ticket
