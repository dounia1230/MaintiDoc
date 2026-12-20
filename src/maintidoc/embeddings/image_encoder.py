"""Embeddings CLIP calculés localement : images et textes dans le même espace.

Par défaut, le CLIP multilingue de LAION (xlm-roberta-base-ViT-B-32, laion5b_s13b_b90k,
licence MIT) : une question en français ou en anglais retrouve les figures proches.
"""

from functools import cache

from PIL import Image

from maintidoc.config import CLIP_CHECKPOINT, CLIP_MODEL


@cache
def modele_clip():
    import open_clip

    modele, _, preparation = open_clip.create_model_and_transforms(
        CLIP_MODEL,
        pretrained=CLIP_CHECKPOINT,
        device="cpu",
        force_quick_gelu=CLIP_CHECKPOINT.lower() == "openai",
    )
    modele.eval()
    return modele, preparation


@cache
def tokeniseur_clip():
    import open_clip

    return open_clip.get_tokenizer(CLIP_MODEL)


def encoder_textes(textes):
    """Vecteurs normalisés de textes, comparables aux vecteurs d'images."""
    import torch

    modele, _ = modele_clip()
    jetons = tokeniseur_clip()(list(textes))
    with torch.inference_mode():
        return modele.encode_text(jetons, normalize=True).cpu().tolist()


def encoder_images(chemins):
    import torch

    modele, preparation = modele_clip()
    images = []
    for chemin in chemins:
        with Image.open(chemin) as image:
            images.append(preparation(image.convert("RGB")))
    with torch.inference_mode():
        return modele.encode_image(torch.stack(images), normalize=True).cpu().tolist()
