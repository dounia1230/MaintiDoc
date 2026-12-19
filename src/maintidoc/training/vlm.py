"""Adaptation LoRA de Qwen2.5-VL sur l'export LLaMA-Factory de MAINTiDOC (L2.4, VLM).

Le modèle quantifié en 4 bits reste gelé : seuls des adaptateurs LoRA s'entraînent, sur
les couches du modèle de langue. La tour de vision n'est pas adaptée, faute d'images en
nombre suffisant. La perte ne porte que sur la réponse JSON de l'assistant : le modèle
apprend à répondre à partir des extraits, pas à recopier l'invite.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

# config fixe USE_HUB_KERNELS=NO avant tout import de transformers.
from maintidoc import config  # noqa: F401
from maintidoc.training.train import _commit

BALISE_IMAGE = "<image>"
# Couches d'attention et MLP du modèle de langue ; la tour de vision (model.visual) a
# aussi des gate_proj, up_proj et down_proj, que l'expression exclut.
CIBLES_LORA = (
    r".*language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
)
PIXELS_MAX = 512 * 28 * 28  # au plus 512 jetons visuels par image
EVALUATIONS = 4
FICHIERS_DU_TRAINER = {
    "trainer_state.json",
    "training_args.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
}


def analyseur() -> argparse.ArgumentParser:
    analyse = argparse.ArgumentParser(
        prog="train_qwen_vl_local.py",
        description="Adaptation LoRA de Qwen2.5-VL sur l'export LLaMA-Factory.",
    )
    analyse.add_argument(
        "--model", required=True, help="modèle de base (Hub ou dossier)"
    )
    analyse.add_argument("--out", required=True, help="dossier des adaptateurs LoRA")
    analyse.add_argument(
        "--train", required=True, help="dossier d'export ou maintidoc_train.json"
    )
    analyse.add_argument(
        "--val", help="maintidoc_val.json ; par défaut, celui du même export"
    )
    analyse.add_argument(
        "--max_steps", type=int, default=-1, help="arrêt après N pas (test rapide)"
    )
    analyse.add_argument("--epochs", type=float, default=2)
    analyse.add_argument(
        "--taux", type=float, default=2e-4, help="taux d'apprentissage"
    )
    analyse.add_argument(
        "--accumulation", type=int, default=8, help="conversations par pas"
    )
    analyse.add_argument("--rang", type=int, default=16, help="rang LoRA")
    analyse.add_argument("--longueur_max", type=int, default=4096)
    analyse.add_argument("--max_pixels", type=int, default=PIXELS_MAX)
    analyse.add_argument("--graine", type=int, default=42)
    return analyse


def fichiers_export(train: Path, val: Path | None = None) -> tuple[Path, Path | None]:
    """--train désigne le dossier d'export ou son maintidoc_train.json."""
    fichier = train / "maintidoc_train.json" if train.is_dir() else train
    if not fichier.is_file():
        raise ValueError(
            f"Export introuvable : {fichier}. Lancez d'abord "
            "uv run maintidoc-dataset exporter (--essai-technique pour un essai)."
        )
    if val is None:
        voisin = fichier.with_name(fichier.name.replace("_train", "_val"))
        val = voisin if voisin != fichier and voisin.is_file() else None
    elif not val.is_file():
        raise ValueError(f"Validation introuvable : {val}")
    return fichier, val


def conversation(entree: dict, dossier: Path) -> tuple[list[dict], list[Path]]:
    """Messages LLaMA-Factory (balise <image> dans le texte) au format Qwen2.5-VL."""
    images = [dossier / chemin for chemin in entree["images"]]
    for image in images:
        if not image.is_file():
            raise ValueError(f"Image introuvable : {image}")
    messages, balises = [], 0
    for message in entree["messages"]:
        contenu = []
        for i, morceau in enumerate(message["content"].split(BALISE_IMAGE)):
            if i:
                contenu.append({"type": "image"})
                balises += 1
                morceau = morceau.removeprefix("\n")
            if morceau:
                contenu.append({"type": "text", "text": morceau})
        messages.append({"role": message["role"], "content": contenu})
    if balises != len(images):
        raise ValueError(f"{balises} balise(s) <image> pour {len(images)} image(s).")
    return messages, images


def _ouvrir(chemin: Path) -> Image.Image:
    with Image.open(chemin) as image:
        return image.convert("RGB")


def encoder(processeur, messages: list[dict], images: list[Path]) -> dict:
    """Jetons d'une conversation ; seuls ceux de la réponse finale ont une étiquette.

    Les logits ne sont calculés que pour la réponse : avec 152 000 jetons de
    vocabulaire, ceux de toute la conversation ne tiendraient pas dans 8 Go.
    """
    import torch

    complet = processeur.apply_chat_template(messages, tokenize=False)
    invite = processeur.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    if not complet.startswith(invite):
        raise ValueError(
            "Le modèle de conversation ne prolonge pas l'invite : masquage impossible."
        )
    ouvertes = [_ouvrir(image) for image in images] or None
    entrees = dict(processeur(text=[complet], images=ouvertes, return_tensors="pt"))
    longueur_invite = processeur(text=[invite], images=ouvertes, return_tensors="pt")[
        "input_ids"
    ].shape[1]
    ids = entrees["input_ids"][0].tolist()
    # Position qui prédit le premier jeton de la réponse, puis la réponse.
    garder = len(ids) - longueur_invite + 1
    etiquettes = [-100] * longueur_invite + ids[longueur_invite:]
    entrees["labels"] = torch.tensor([etiquettes[-garder:]])
    entrees["logits_to_keep"] = garder
    return entrees


def encoder_tout(
    processeur, conversations: list[tuple[list[dict], list[Path]]], longueur_max: int
) -> tuple[list[dict], int]:
    """Conversations encodées et nombre d'écartées : trop longues, elles ne sont pas
    tronquées, car une réponse coupée apprendrait un JSON incomplet."""
    gardees, ecartees = [], 0
    for messages, images in conversations:
        encode = encoder(processeur, messages, images)
        if encode["input_ids"].shape[1] > longueur_max:
            ecartees += 1
            continue
        gardees.append(encode)
    return gardees, ecartees


def arguments_entrainement(
    options: argparse.Namespace, sortie: Path, exemples: int, validation: bool
) -> dict:
    """Une conversation par passage (images de tailles variables), bf16, 8 Go."""
    pas_par_epoch = math.ceil(exemples / options.accumulation)
    total = (
        options.max_steps
        if options.max_steps > 0
        else math.ceil(options.epochs * pas_par_epoch)
    )
    pas_evaluation = max(1, total // EVALUATIONS)
    mlflow = importlib.util.find_spec("mlflow") is not None
    return {
        "output_dir": str(sortie / "points"),
        "max_steps": options.max_steps,
        "num_train_epochs": options.epochs,
        "learning_rate": options.taux,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": options.accumulation,
        "warmup_steps": 0.05,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch",
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": max(1, pas_evaluation // 3),
        "eval_strategy": "steps" if validation else "no",
        "eval_steps": pas_evaluation,
        "prediction_loss_only": True,
        "save_strategy": "steps" if validation else "no",
        "save_steps": pas_evaluation,
        "save_total_limit": 2,
        "save_only_model": True,
        "load_best_model_at_end": validation,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "seed": options.graine,
        "dataloader_num_workers": 0,
        "report_to": ["mlflow"] if mlflow else "none",
        "run_name": sortie.name,
    }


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


def _premier(lot: list[dict]) -> dict:
    # Lots d'une conversation, déjà encodée avec sa dimension de lot.
    return lot[0]


def _copier_point(chemin: str | None, sortie: Path) -> int:
    """Copie les adaptateurs du point retenu depuis le disque et renvoie son étape."""
    if not chemin:
        raise RuntimeError("Aucun point de contrôle retenu sur la validation.")
    for fichier in Path(chemin).iterdir():
        if fichier.is_file() and not (
            fichier.name in FICHIERS_DU_TRAINER or fichier.name.startswith("rng_state")
        ):
            shutil.copy2(fichier, sortie / fichier.name)
    return int(Path(chemin).name.rsplit("-", 1)[-1])


def _lancer(
    options: argparse.Namespace,
    train: list[tuple[list[dict], list[Path]]],
    val: list[tuple[list[dict], list[Path]]],
    sortie: Path,
    suivi: Callable[[str], None],
) -> dict:
    """Charge le modèle 4 bits, ajoute les adaptateurs et entraîne."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Un GPU CUDA est nécessaire pour l'adaptation en 4 bits.")
    processeur = AutoProcessor.from_pretrained(
        options.model,
        size={"longest_edge": options.max_pixels, "shortest_edge": 56 * 56},
    )
    encodes_train, longues_train = encoder_tout(processeur, train, options.longueur_max)
    encodes_val, longues_val = encoder_tout(processeur, val, options.longueur_max)
    longueurs = sorted(e["input_ids"].shape[1] for e in encodes_train)
    suivi(
        f"Conversations : {len(encodes_train)} en train, {len(encodes_val)} en "
        f"validation ; écartées car trop longues : {longues_train + longues_val}. "
        f"Jetons : médiane {longueurs[len(longueurs) // 2]}, max {longueurs[-1]}."
    )
    modele = AutoModelForImageTextToText.from_pretrained(
        options.model, **options_chargement(AutoConfig.from_pretrained(options.model))
    )
    reparees = reparer_couches_non_quantifiees(modele)
    if reparees:
        suivi(f"Couches exclues de la quantification remises en bf16 : {reparees}")
    modele.config.use_cache = False
    modele.enable_input_require_grads()
    modele = get_peft_model(
        modele,
        LoraConfig(
            r=options.rang,
            lora_alpha=2 * options.rang,
            lora_dropout=0.05,
            target_modules=CIBLES_LORA,
            task_type="CAUSAL_LM",
        ),
    )
    entraines, total = modele.get_nb_trainable_parameters()
    shutil.rmtree(sortie / "points", ignore_errors=True)  # reste d'un lancement arrêté
    args = arguments_entrainement(
        options, sortie, len(encodes_train), bool(encodes_val)
    )
    entraineur = Trainer(
        model=modele,
        args=TrainingArguments(**args),
        train_dataset=encodes_train,
        eval_dataset=encodes_val or None,
        data_collator=_premier,
    )
    perte_initiale = entraineur.evaluate()["eval_loss"] if encodes_val else None
    entraineur.train()
    etat = entraineur.state
    if encodes_val:
        etape = _copier_point(etat.best_model_checkpoint, sortie)
    else:
        modele.save_pretrained(str(sortie))
        etape = etat.global_step
    processeur.save_pretrained(str(sortie))
    shutil.rmtree(sortie / "points", ignore_errors=True)
    return {
        "arguments": args,
        "parametres_entraines": entraines,
        "parametres_total": total,
        "ecartees_trop_longues": {"train": longues_train, "val": longues_val},
        "perte_val_initiale": perte_initiale,
        "meilleure_perte_val": etat.best_metric,
        "etape_retenue": etape,
        "etapes": etat.global_step,
        "memoire_gpu_max_go": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "historique": etat.log_history,
    }


def _empreinte(chemin: Path | None) -> str | None:
    return hashlib.sha256(chemin.read_bytes()).hexdigest() if chemin else None


def _lire(chemin: Path | None) -> list[tuple[list[dict], list[Path]]]:
    if chemin is None:
        return []
    entrees = json.loads(chemin.read_text(encoding="utf-8"))
    return [conversation(entree, chemin.parent) for entree in entrees]


def entrainer(
    options: argparse.Namespace, suivi: Callable[[str], None] = print
) -> Path:
    """Entraîne les adaptateurs dans --out et y écrit entrainement.json."""
    train, val = fichiers_export(
        Path(options.train), Path(options.val) if options.val else None
    )
    provenance = train.parent / "export.json"
    export = (
        json.loads(provenance.read_text(encoding="utf-8"))
        if provenance.is_file()
        else {}
    )
    # Lu avant de charger le modèle : une image manquante s'arrête tout de suite.
    conversations_train, conversations_val = _lire(train), _lire(val)
    if not conversations_train:
        raise ValueError(f"Aucune conversation dans {train}.")
    sortie = Path(options.out)
    sortie.mkdir(parents=True, exist_ok=True)
    debut = datetime.now(timezone.utc)
    resultat = _lancer(options, conversations_train, conversations_val, sortie, suivi)
    fiche = {
        "modele_de_base": options.model,
        "essai_technique": bool(export.get("essai_technique", False)),
        "export": export,
        "fichiers": {"train": str(train), "val": str(val) if val else None},
        "empreintes": {"train": _empreinte(train), "val": _empreinte(val)},
        "conversations": {
            "train": len(conversations_train),
            "val": len(conversations_val),
        },
        "reglages": vars(options),
        "commit": _commit(),
        "debut": debut.isoformat(timespec="seconds"),
        "fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **resultat,
    }
    (sortie / "entrainement.json").write_text(
        json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return sortie


def main(argv: list[str] | None = None) -> None:
    options = analyseur().parse_args(argv)
    try:
        sortie = entrainer(options)
    except KeyboardInterrupt:
        raise SystemExit("Interrompu.") from None
    except (ValueError, RuntimeError) as erreur:
        raise SystemExit(str(erreur)) from erreur
    print(f"Adaptateurs enregistrés : {sortie}")
