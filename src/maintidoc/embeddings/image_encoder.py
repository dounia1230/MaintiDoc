"""Embeddings visuels CLIP calculés localement."""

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


def encoder_images(chemins):
    import torch

    modele, preparation = modele_clip()
    images = []
    for chemin in chemins:
        with Image.open(chemin) as image:
            images.append(preparation(image.convert("RGB")))
    with torch.inference_mode():
        return modele.encode_image(torch.stack(images), normalize=True).cpu().tolist()
