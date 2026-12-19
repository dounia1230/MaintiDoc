"""Les données locales, anciennes ou nouvelles, ne doivent jamais être versionnées."""

import shutil
import subprocess
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("git") is None, reason="git absent")
@pytest.mark.parametrize(
    "chemin",
    [
        "data/documents/manuel.pdf",
        "data/images/photo.png",
        "data/processed/figures/manuel/page_1_figure_1.png",
        "data/processed/descriptions/cle.json",
        # Dossiers d'avant la réorganisation, encore présents dans d'autres clones.
        "data/manuels/manuel.pdf",
        "data/photos/photo.png",
        "data/figures/manuel/page_1_figure_1.png",
        "data/descriptions/cle.json",
        # Jeu d'adaptation : il contient des extraits des manuels.
        "data/datasets/reranker/exemples.jsonl",
        "data/datasets/llamafactory/images/cle.png",
        "data/modeles/reranker/essai-technique-001/modele/model.safetensors",
        "data/datasets/essai-technique/llamafactory/maintidoc_train.json",
        "outputs/maintidoc-qwen25vl-3b-lora/adapter_model.safetensors",
    ],
)
def test_donnees_locales_ignorees_par_git(chemin):
    resultat = subprocess.run(
        ["git", "check-ignore", "-q", chemin], cwd=RACINE, check=False
    )
    assert resultat.returncode == 0, f"{chemin} n'est pas ignoré par Git"


@pytest.mark.skipif(shutil.which("git") is None, reason="git absent")
def test_gitkeep_des_datasets_versionne():
    resultat = subprocess.run(
        ["git", "check-ignore", "-q", "data/datasets/.gitkeep"], cwd=RACINE, check=False
    )
    assert resultat.returncode == 1
