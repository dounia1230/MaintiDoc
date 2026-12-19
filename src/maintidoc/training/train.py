"""Fine-tuning du reranker bge-reranker-v2-m3 sur le jeu d'adaptation (livrable L2.4).

Chaque modèle est enregistré dans data/modeles/reranker/<version>/ avec ses réglages,
l'empreinte des exemples d'entraînement et de validation, et le score de validation.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from maintidoc import config

ETIQUETTE_ESSAI = "essai-technique"
ETIQUETTE = "reranker"
NEGATIFS_PAR_QUESTION = 7
PARTIES = ("train", "val", "test")
METRIQUE = "eval_val_ndcg@10"


@dataclass
class Reglages:
    """Réglages prudents pour un petit jeu : peu d'epochs, taux faible."""

    epochs: int = 2
    taux: float = 2e-5
    accumulation: int = 4
    questions_par_pas: int = 4
    longueur_max: int = 512
    graine: int = 42
    echauffement: float = 0.1
    evaluations_par_epoch: int = 3


def dossier_versions() -> Path:
    return config.dossier("modeles") / "reranker"


def exemples_par_partie(
    exemples: list[dict], essai_technique: bool
) -> dict[str, list[dict]]:
    """Exemples validés par partie ; un essai technique prend aussi ceux à vérifier."""
    statuts = {"valide", "a_verifier"} if essai_technique else {"valide"}
    return {
        partie: [e for e in exemples if e["split"] == partie and e["statut"] in statuts]
        for partie in PARTIES
    }


def empreinte(exemples: list[dict]) -> str:
    """SHA-256 des exemples, indépendant de leur ordre dans le fichier."""
    tries = sorted(exemples, key=lambda e: e["id"])
    texte = json.dumps(tries, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def colonnes_entrainement(exemples: list[dict]) -> tuple[dict[str, list[str]], int]:
    """Colonnes (question, positif, 7 négatifs) ; les exemples incomplets sont comptés."""
    noms = ["query", "positive"] + [
        f"negative_{i}" for i in range(1, NEGATIFS_PAR_QUESTION + 1)
    ]
    colonnes = {nom: [] for nom in noms}
    ignores = 0
    for exemple in exemples:
        negatifs = sorted(exemple["negatifs"] or [], key=lambda n: n["rang"])
        if len(negatifs) < NEGATIFS_PAR_QUESTION:
            ignores += 1
            continue
        colonnes["query"].append(exemple["question"])
        colonnes["positive"].append(exemple["positif"]["texte"])
        for i, negatif in enumerate(negatifs[:NEGATIFS_PAR_QUESTION], start=1):
            colonnes[f"negative_{i}"].append(negatif["texte"])
    return colonnes, ignores


def echantillons_validation(exemples: list[dict]) -> list[dict]:
    """Positif et négatifs de chaque exemple de validation, pour choisir le meilleur point."""
    return [
        {
            "query": e["question"],
            "positive": [e["positif"]["texte"]],
            "negative": [
                n["texte"] for n in sorted(e["negatifs"], key=lambda n: n["rang"])
            ],
        }
        for e in exemples
        if e["negatifs"]
    ]


def prochaine_version(dossier: Path, essai_technique: bool) -> str:
    """essai-technique-001, essai-technique-002… ou reranker-001… : un numéro commun."""
    etiquette = ETIQUETTE_ESSAI if essai_technique else ETIQUETTE
    numeros = [
        int(m.group(1))
        for chemin in (dossier.iterdir() if dossier.is_dir() else [])
        if (m := re.fullmatch(r"(?:essai-technique|reranker)-(\d{3})", chemin.name))
    ]
    return f"{etiquette}-{max(numeros, default=0) + 1:03d}"


def geler_plongements(modele) -> tuple[int, int]:
    """Gèle la table du vocabulaire (256M des 568M paramètres de XLM-R large).

    Ses gradients et ses états d'optimiseur ne tiennent pas en 8 Go avec le reste,
    et un petit jeu ne doit pas déplacer les vecteurs des 250 000 jetons multilingues.
    Renvoie le nombre de paramètres entraînés et le total.
    """
    for nom, parametre in modele.named_parameters():
        if "word_embeddings" in nom:
            parametre.requires_grad_(False)
    parametres = list(modele.parameters())
    entraines = sum(p.numel() for p in parametres if p.requires_grad)
    return entraines, sum(p.numel() for p in parametres)


def arguments(reglages: Reglages, sortie: Path, etapes_par_epoch: int) -> dict:
    """Arguments du Trainer : bf16, AdamW 8 bits et points de contrôle pour tenir en 8 Go."""
    pas_evaluation = max(1, etapes_par_epoch // reglages.evaluations_par_epoch)
    mlflow = importlib.util.find_spec("mlflow") is not None
    return {
        "output_dir": str(sortie / "points"),
        "num_train_epochs": reglages.epochs,
        "learning_rate": reglages.taux,
        "per_device_train_batch_size": reglages.questions_par_pas,
        "gradient_accumulation_steps": reglages.accumulation,
        "warmup_steps": reglages.echauffement,
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "optim": "adamw_bnb_8bit",
        "bf16": True,
        "gradient_checkpointing": True,
        "eval_strategy": "steps",
        "eval_steps": pas_evaluation,
        "save_strategy": "steps",
        "save_steps": pas_evaluation,
        "save_total_limit": 2,
        "save_only_model": True,
        "load_best_model_at_end": True,
        "metric_for_best_model": METRIQUE,
        "greater_is_better": True,
        "logging_steps": max(1, pas_evaluation // 2),
        "seed": reglages.graine,
        "dataloader_num_workers": 0,
        "report_to": ["mlflow"] if mlflow else "none",
        "run_name": sortie.name,
    }


def _lancer(
    colonnes: dict[str, list[str]],
    validation: list[dict],
    args: dict,
    reglages: Reglages,
    sortie: Path,
) -> dict:
    """Entraîne le reranker et enregistre le meilleur point sur la validation."""
    # Imports lourds : chargés seulement pour un vrai entraînement.
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.evaluation import (
        CrossEncoderRerankingEvaluator,
    )

    from maintidoc.training.perte import PerteParGroupe

    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    modele = CrossEncoder(
        config.RERANKER_MODEL, max_length=reglages.longueur_max, device=peripherique
    )
    entraines, total = geler_plongements(modele)
    # Entropie croisée sur le positif et ses 7 négatifs difficiles, logits bruts :
    # la recette de bge-reranker, sans négatifs aléatoires, en un passage par lot.
    perte = PerteParGroupe(modele)
    evaluateur = CrossEncoderRerankingEvaluator(
        samples=validation, at_k=10, name="val", batch_size=16, write_csv=False
    )
    score_initial = evaluateur(modele)["val_ndcg@10"]
    entraineur = CrossEncoderTrainer(
        model=modele,
        args=CrossEncoderTrainingArguments(**args),
        train_dataset=Dataset.from_dict(colonnes),
        loss=perte,
        evaluator=evaluateur,
    )
    entraineur.train()
    # load_best_model_at_end a rechargé le meilleur point avant cet enregistrement.
    modele.save_pretrained(str(sortie / "modele"))
    etat = entraineur.state
    meilleur = etat.best_model_checkpoint or ""
    shutil.rmtree(sortie / "points", ignore_errors=True)
    return {
        "parametres_entraines": entraines,
        "parametres_total": total,
        "score_val_initial": score_initial,
        "meilleur_score": etat.best_metric,
        "meilleure_etape": int(meilleur.rsplit("-", 1)[-1]) if meilleur else None,
        "etapes": etat.global_step,
        "historique": [ligne for ligne in etat.log_history if METRIQUE in ligne],
    }


def _commit() -> str | None:
    try:
        resultat = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return resultat.stdout.strip()


def entrainer(
    exemples: list[dict],
    reglages: Reglages | None = None,
    essai_technique: bool = False,
    suivi: Callable[[str], None] = print,
) -> Path:
    """Entraîne une nouvelle version et renvoie son dossier."""
    reglages = reglages or Reglages()
    parties = exemples_par_partie(exemples, essai_technique)
    if not parties["train"] or not parties["val"]:
        raise ValueError(
            "Pas assez d'exemples validés en train et en val : lancez d'abord "
            "uv run maintidoc-dataset verifier, ou --essai-technique pour un essai "
            "sur les exemples non vérifiés."
        )
    colonnes, ignores = colonnes_entrainement(parties["train"])
    validation = echantillons_validation(parties["val"])
    racine = dossier_versions()
    version = prochaine_version(racine, essai_technique)
    sortie = racine / version
    sortie.mkdir(parents=True)
    questions = len(colonnes["query"])
    pas_par_epoch = max(
        1, questions // (reglages.questions_par_pas * reglages.accumulation)
    )
    args = arguments(reglages, sortie, pas_par_epoch)
    suivi(
        f"Version {version} : {questions} questions d'entraînement, {len(validation)} de validation."
    )
    debut = datetime.now(timezone.utc)
    resultat = _lancer(colonnes, validation, args, reglages, sortie)
    fiche = {
        "version": version,
        "essai_technique": essai_technique,
        "modele_de_base": config.RERANKER_MODEL,
        "reglages": asdict(reglages),
        "arguments": args,
        "empreinte": empreinte(parties["train"] + parties["val"]),
        "exemples": {partie: len(liste) for partie, liste in parties.items()}
        | {"ignores": ignores},
        "commit": _commit(),
        "debut": debut.isoformat(timespec="seconds"),
        "fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **resultat,
    }
    (sortie / "entrainement.json").write_text(
        json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return sortie
