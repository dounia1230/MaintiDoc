"""Service de maintenance simulé : lecture par site et création de tickets."""

import shutil
from pathlib import Path

import pytest

from maintidoc import config
from maintidoc.database import maintenance
from maintidoc.mcp import maintenance_outils as outils

GRAINE = Path(__file__).resolve().parents[1] / "data" / "maintenance" / "parc_demo.json"
TECH_CASA = {"identifiant": "tech.casa", "role": "technicien", "sites": ["CASA"]}
TECH_RABAT = {"identifiant": "tech.rabat", "role": "technicien", "sites": ["RABAT"]}
LECTEUR = {"identifiant": "lecteur.casa", "role": "lecteur", "sites": ["CASA"]}


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "maintenance").mkdir()
    shutil.copy(GRAINE, tmp_path / "maintenance" / "parc_demo.json")
    return tmp_path


def nombre_tickets():
    with maintenance.connexion() as conn:
        return conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


def test_historique_trie_et_equipement(base):
    historique = outils.historique_equipement(TECH_CASA, " imp-casa-01 ")
    assert historique["equipement"]["id"] == "IMP-CASA-01"
    assert historique["equipement"]["modele"] == "Epson ET-2850"
    dates = [i["date"] for i in historique["interventions"]]
    assert dates == sorted(dates, reverse=True)
    assert len(dates) == 6


def test_autre_site_refuse_et_equipement_inconnu(base):
    with pytest.raises(outils.RefusMaintenance, match="^Accès refusé"):
        outils.historique_equipement(TECH_CASA, "IMP-RABAT-01")
    with pytest.raises(outils.RefusMaintenance, match="^Accès refusé"):
        outils.tickets_ouverts_equipement(TECH_RABAT, "IMP-CASA-02")
    with pytest.raises(
        outils.RefusMaintenance, match="^Équipement inconnu : IMP-CASA-09"
    ):
        outils.tickets_ouverts_equipement(TECH_CASA, "IMP-CASA-09")


def test_lecteur_consulte_et_tickets_fermes_exclus(base):
    tickets = outils.tickets_ouverts_equipement(LECTEUR, "IMP-CASA-02")
    assert tickets["equipement"] == "IMP-CASA-02"
    assert [t["id"] for t in tickets["tickets"]] == ["T-0001"]
    assert set(tickets["tickets"][0]) >= {
        "id",
        "equipement",
        "titre",
        "description",
        "statut",
        "cree_par",
        "cree_le",
    }
    assert outils.tickets_ouverts_equipement(TECH_CASA, "IMP-CASA-01")["tickets"] == []


def test_base_creee_depuis_la_graine_puis_reinitialisee(base):
    assert not maintenance.chemin_base().exists()
    with maintenance.connexion() as conn:
        ticket = maintenance.inserer_ticket(
            conn, "IMP-CASA-01", "Titre", "Description", "tech.casa", "b1"
        )
    assert ticket["id"] == "T-0004"
    assert ticket["statut"] == "ouvert"
    assert nombre_tickets() == 4
    maintenance.initialiser(reinitialiser=True)
    with maintenance.connexion() as conn:
        assert maintenance.ticket_par_brouillon(conn, "b1") is None
    assert nombre_tickets() == 3
