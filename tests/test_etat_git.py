"""État Git enregistré avec chaque entraînement ; un vrai run part d'un arbre propre."""

import shutil
import subprocess

import pytest

from maintidoc.training import depot


@pytest.mark.skipif(shutil.which("git") is None, reason="git absent")
def test_etat_du_depot_signale_les_modifications(tmp_path):
    def git(*arguments):
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *arguments],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-qm", "init")
    etat = depot.etat_depot(tmp_path)
    assert len(etat["commit"]) == 40 and etat["arbre_modifie"] is False
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    assert depot.etat_depot(tmp_path)["arbre_modifie"] is True


def test_etat_hors_depot_inconnu(tmp_path):
    assert depot.etat_depot(tmp_path / "absent") == {
        "commit": None,
        "arbre_modifie": None,
    }


def test_vrai_entrainement_exige_un_arbre_propre():
    with pytest.raises(ValueError, match="commit"):
        depot.exiger_propre({"commit": "abc", "arbre_modifie": True}, False)
    with pytest.raises(ValueError, match="Git"):
        depot.exiger_propre({"commit": None, "arbre_modifie": None}, False)
    # Un essai technique part tel quel : l'indicateur est seulement enregistré.
    depot.exiger_propre({"commit": "abc", "arbre_modifie": True}, True)
    depot.exiger_propre({"commit": "abc", "arbre_modifie": False}, False)
