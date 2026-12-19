"""Métadonnées documentaires lues dans data/documents/manifest.csv."""

from pathlib import Path

import pytest

from maintidoc import config
from maintidoc.ingestion import manifeste

ENTETE = (
    "doc_id,titre,fabricant,modele,famille,equipment_id,langue,version,"
    "droits_acces,url_source,date_telechargement,licence\n"
)


def ecrire(chemin: Path, *lignes: str) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(ENTETE + "".join(ligne + "\n" for ligne in lignes), "utf-8")
    return chemin


def test_metadonnees_lues_dans_le_manifeste(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    ecrire(
        tmp_path / "documents" / "manifest.csv",
        'fiche-p101,"Fiche, interne",MAINTiDOC,Etanorm-RX,pompe,P-101,fr,v2,'
        "chef_equipe,,2026-12-19,document fictif",
    )
    assert manifeste.metadonnees_document(Path("fiche-p101.pdf")) == {
        "famille": "pompe",
        "equipment_id": "P-101",
        "version_document": "v2",
        "droits_acces": "chef_equipe",
    }


def test_document_absent_ou_manifeste_absent_valeurs_par_defaut(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    attendu = {
        "famille": "inconnue",
        "equipment_id": "",
        "version_document": "inconnue",
        "droits_acces": "technicien",
    }
    assert manifeste.metadonnees_document(Path("importe.pdf")) == attendu
    ecrire(tmp_path / "documents" / "manifest.csv", "autre,T,F,M,pompe,,fr,1,admin,,,")
    assert manifeste.metadonnees_document(Path("importe.pdf")) == attendu


def test_droits_inconnus_ou_colonne_absente_refuses(tmp_path):
    chemin = ecrire(tmp_path / "m.csv", "doc,T,F,M,pompe,,fr,1,lecteur,,,")
    with pytest.raises(ValueError, match="droits_acces"):
        manifeste.lire_manifeste(chemin)
    chemin.write_text("doc_id,titre\ndoc,T\n", "utf-8")
    with pytest.raises(ValueError, match="colonnes"):
        manifeste.lire_manifeste(chemin)
