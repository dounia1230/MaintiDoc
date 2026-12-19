"""Service de maintenance simulé : lecture par site et création de tickets."""

import shutil
import threading
import time
from pathlib import Path

import pytest

from maintidoc import config
from maintidoc.database import maintenance
from maintidoc.mcp import maintenance_outils as outils
from maintidoc.security.jetons import (
    DUREE_APPROBATION,
    empreinte_brouillon,
    jeton_identite,
    signer,
)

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


TITRE = "Bourrage"
DESCRIPTION = "Bourrages répétés"


def jeton(
    utilisateur="tech.casa",
    equipement="IMP-CASA-01",
    titre=TITRE,
    description=DESCRIPTION,
    brouillon="b1",
    maintenant=None,
):
    charge = {
        "type": "approbation",
        "brouillon": brouillon,
        "utilisateur": utilisateur,
        "equipement": equipement,
        "empreinte": empreinte_brouillon(equipement, titre, description),
    }
    return signer(charge, DUREE_APPROBATION, maintenant=maintenant)


def creer(utilisateur=TECH_CASA, equipement="IMP-CASA-01", titre=TITRE, **options):
    j = options.pop("jeton", None) or jeton()
    return outils.creer_ticket(
        utilisateur, equipement, titre, DESCRIPTION, j, **options
    )


def test_creation_puis_meme_brouillon_meme_ticket(base, secret):
    j = jeton()
    premier = outils.creer_ticket(TECH_CASA, "IMP-CASA-01", TITRE, DESCRIPTION, j)
    second = outils.creer_ticket(TECH_CASA, "imp-casa-01", TITRE, DESCRIPTION, j)
    assert (premier["id"], premier["deja_cree"]) == ("T-0004", False)
    assert (second["id"], second["deja_cree"]) == ("T-0004", True)
    assert premier["cree_par"] == "tech.casa" and premier["titre"] == TITRE
    assert nombre_tickets() == 4


def test_deux_clics_simultanes_un_seul_ticket(base, secret):
    j = jeton()
    barriere = threading.Barrier(2)
    resultats = []

    def cliquer():
        barriere.wait()
        resultats.append(
            outils.creer_ticket(TECH_CASA, "IMP-CASA-01", TITRE, DESCRIPTION, j)
        )

    fils = [threading.Thread(target=cliquer) for _ in range(2)]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join(timeout=20)
    assert len(resultats) == 2
    assert {r["id"] for r in resultats} == {"T-0004"}
    assert sorted(r["deja_cree"] for r in resultats) == [False, True]
    assert nombre_tickets() == 4


@pytest.mark.parametrize(
    "options, message",
    [
        (
            {"titre": "Autre titre"},
            "Le contenu du ticket ne correspond pas au brouillon approuvé",
        ),
        (
            {"jeton": "utilisateur"},
            "Jeton d'approbation émis pour un autre utilisateur",
        ),
        (
            {"jeton": "equipement"},
            "Jeton d'approbation émis pour un autre équipement",
        ),
        ({"jeton": "abc.def"}, "Jeton d'approbation invalide"),
    ],
)
def test_jeton_ou_contenu_refuses(base, secret, options, message):
    remplacements = {
        "utilisateur": lambda: jeton(utilisateur="tech.rabat"),
        "equipement": lambda: jeton(equipement="IMP-CASA-02"),
        "abc.def": lambda: "abc.def",
    }
    if "jeton" in options:
        options = {"jeton": remplacements[options["jeton"]]()}
    with pytest.raises(outils.RefusMaintenance, match=message):
        creer(**options)
    assert nombre_tickets() == 3


def test_lecteur_et_autre_site_refuses_avant_le_jeton(base, secret):
    with pytest.raises(
        outils.RefusMaintenance,
        match="Accès refusé : votre compte ne peut pas créer de ticket.",
    ):
        creer(utilisateur=LECTEUR, jeton=jeton(utilisateur="lecteur.casa"))
    with pytest.raises(outils.RefusMaintenance, match="^Accès refusé"):
        creer(utilisateur=TECH_RABAT, jeton=jeton(utilisateur="tech.rabat"))
    assert nombre_tickets() == 3


def test_jeton_expire(base, secret):
    t0 = time.time()
    j = jeton(maintenant=t0)
    with pytest.raises(outils.RefusMaintenance, match="Jeton d'approbation expiré"):
        creer(jeton=j, maintenant=t0 + 121)
    assert nombre_tickets() == 3
    ticket = creer(jeton=j, maintenant=t0)
    rappel = creer(jeton=j, maintenant=t0 + 999)
    assert rappel["id"] == ticket["id"] and rappel["deja_cree"] is True


def test_jeton_d_identite_refuse_comme_approbation(base, secret):
    with pytest.raises(outils.RefusMaintenance, match="Jeton d'approbation invalide"):
        creer(jeton=jeton_identite("tech.casa"))
