"""Qwen2.5-VL en 4 bits sur le GPU local : un seul chargement pour tous les usages.

L'entraînement LoRA, l'évaluation et l'API chargent le modèle par charger_qwen_vl, qui
corrige deux pièges de transformers 5.27 avec les modèles déjà quantifiés (…-bnb-4bit).
"""

from collections.abc import Callable
from pathlib import Path

from PIL import Image

# config fixe USE_HUB_KERNELS=NO avant tout import de transformers.
from maintidoc import config  # noqa: F401

PIXELS_MIN = 56 * 56
PIXELS_MAX = 512 * 28 * 28  # au plus 512 jetons visuels par image


def options_chargement(configuration) -> dict:
    """Arguments de from_pretrained ; un modèle déjà quantifié garde sa configuration.

    Passer quantization_config=None effacerait celle du modèle (…-bnb-4bit) : ses poids
    4 bits empaquetés seraient alors chargés dans un modèle bf16.
    """
    import torch

    options = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if getattr(configuration, "quantization_config", None) is None:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return options


def reparer_couches_non_quantifiees(modele) -> list[str]:
    """Remet en nn.Linear les Linear4bit dont le poids n'est pas empaqueté en 4 bits.

    transformers 5.27 convertit le merger de la tour de vision alors que la configuration
    du modèle l'exclut (llm_int8_skip_modules) : ses poids restent en bf16 et
    bitsandbytes échoue à la première image. Renvoie les noms des couches remises.
    """
    import torch
    from bitsandbytes.nn import Linear4bit

    reparees = []
    for nom, module in list(modele.named_modules()):
        poids = getattr(module, "weight", None)
        if not isinstance(module, Linear4bit) or poids is None or poids.shape[1] == 1:
            continue
        lineaire = torch.nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=poids.device,
            dtype=poids.dtype,
        )
        lineaire.weight.data.copy_(poids.data)
        if module.bias is not None:
            lineaire.bias.data.copy_(module.bias.data)
        lineaire.requires_grad_(False)
        parent, _, enfant = nom.rpartition(".")
        setattr(modele.get_submodule(parent), enfant, lineaire)
        reparees.append(nom)
    return reparees


def ouvrir_image(chemin: Path) -> Image.Image:
    """Image en RVB, fichier refermé aussitôt."""
    with Image.open(chemin) as image:
        return image.convert("RGB")


def charger_processeur(modele: str, max_pixels: int = PIXELS_MAX):
    """Processeur texte et image ; la taille des images borne les jetons visuels."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        modele, size={"longest_edge": max_pixels, "shortest_edge": PIXELS_MIN}
    )


def charger_qwen_vl(
    modele: str,
    adaptateur: str | Path | None = None,
    suivi: Callable[[str], None] = print,
):
    """Modèle 4 bits sur le GPU, avec les adaptateurs LoRA de `adaptateur` s'il y en a."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    if not torch.cuda.is_available():
        raise RuntimeError("Un GPU CUDA est nécessaire pour Qwen2.5-VL en 4 bits.")
    reseau = AutoModelForImageTextToText.from_pretrained(
        modele, **options_chargement(AutoConfig.from_pretrained(modele))
    )
    reparees = reparer_couches_non_quantifiees(reseau)
    if reparees:
        suivi(f"Couches exclues de la quantification remises en bf16 : {reparees}")
    if adaptateur is not None:
        from peft import PeftModel

        reseau = PeftModel.from_pretrained(reseau, str(adaptateur))
    return reseau
