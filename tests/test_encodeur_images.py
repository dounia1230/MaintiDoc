"""Encodeur CLIP multilingue : textes FR/EN et images dans le même espace."""

import os

import pytest
import torch
from PIL import Image, ImageDraw

from maintidoc.embeddings import image_encoder


def test_textes_encodes_et_normalises_par_le_modele_clip(monkeypatch):
    appels = []

    class Modele:
        def encode_text(self, jetons, normalize):
            appels.append(
                (jetons.shape[0], normalize, torch.is_inference_mode_enabled())
            )
            return torch.tensor([[0.6, 0.8]] * jetons.shape[0])

    def tokeniser(textes):
        appels.append(list(textes))
        return torch.zeros(len(textes), 4, dtype=torch.long)

    monkeypatch.setattr(image_encoder, "modele_clip", lambda: (Modele(), None))
    monkeypatch.setattr(image_encoder, "tokeniseur_clip", lambda: tokeniser)
    vecteurs = image_encoder.encoder_textes(["pompe centrifuge", "centrifugal pump"])
    assert vecteurs == [pytest.approx([0.6, 0.8])] * 2
    assert appels == [["pompe centrifuge", "centrifugal pump"], (2, True, True)]


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_TESTS") != "1",
    reason="Modèle CLIP multilingue réel requis : RUN_MODEL_TESTS=1",
)
def test_recherche_texte_image_en_francais_et_en_anglais(tmp_path):
    chemins = []
    for nom, forme in (("cercle", "ellipse"), ("carre", "rectangle")):
        image = Image.new("RGB", (224, 224), "white")
        couleur = "red" if nom == "cercle" else "blue"
        getattr(ImageDraw.Draw(image), forme)((40, 40, 184, 184), fill=couleur)
        chemins.append(tmp_path / f"{nom}.png")
        image.save(chemins[-1])
    images = torch.tensor(image_encoder.encoder_images(chemins))
    textes = torch.tensor(
        image_encoder.encoder_textes(
            [
                "un disque rouge",
                "a red circle",
                "un carré bleu",
                "a blue square",
            ]
        )
    )
    meilleures = (textes @ images.T).argmax(dim=1).tolist()
    assert meilleures == [0, 0, 1, 1]
