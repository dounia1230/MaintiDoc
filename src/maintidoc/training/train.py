"""Fine-tuning du reranker bge-reranker-v2-m3 sur le jeu d'adaptation (livrable L2.4).

Chaque modèle est enregistré dans data/modeles/reranker/<version>/ avec ses réglages,
l'empreinte des exemples d'entraînement et de validation, et le score de validation.

Le meilleur point est choisi comme on évalue le test : chaque question de validation
reclasse les 20 candidats réels de la recherche. Ses négatifs filtrés ne suffiraient
pas : le filtrage garde seulement ceux que le reranker de base classe déjà sous le
positif, et le modèle de base y obtient la note maximale.
"""

import hashlib
import importlib.util
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from maintidoc import config
from maintidoc.training.courbe import courbe_par_epoch
from maintidoc.training.dataset import cle_element
from maintidoc.training.depot import etat_depot, exiger_propre

ETIQUETTE_ESSAI = "essai-technique"
ETIQUETTE = "reranker"
NEGATIFS_PAR_QUESTION = 7
PARTIES = ("train", "val", "test")
METRIQUE = "eval_val_mrr@10"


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
    # Arrêt après N pas (essai de la chaîne) ; None : toutes les epochs.
    pas_max: int | None = None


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


def echantillons_validation(listes: list[tuple[dict, list[Document]]]) -> list[dict]:
    """Les candidats de la recherche pour chaque question de validation.

    Les pertinents sont les candidats du groupe du positif ; si aucun n'a été trouvé,
    le texte du positif, absent des documents, fait compter la question 0.
    """
    echantillons = []
    for exemple, documents in listes:
        pertinents = [
            d.page_content for d in documents if cle_element(d) in exemple["pertinents"]
        ]
        echantillons.append(
            {
                "query": exemple["question"],
                "positive": pertinents or [exemple["positif"]["texte"]],
                "documents": [d.page_content for d in documents],
            }
        )
    return echantillons


def evaluateur_validation(echantillons: list[dict]):
    """MRR@10 sur les candidats tels quels : un positif absent n'est pas réinséré."""
    from sentence_transformers.cross_encoder.evaluation import (
        CrossEncoderRerankingEvaluator,
    )

    return CrossEncoderRerankingEvaluator(
        samples=echantillons,
        at_k=10,
        always_rerank_positives=False,
        name="val",
        batch_size=16,
        write_csv=False,
    )


def conserver_meilleur_point(chemin: str | None, sortie: Path) -> int:
    """Copie le point retenu dans sortie/modele et renvoie son étape.

    Le Trainer recharge ce point en mémoire, mais il ne signale un échec que dans le
    journal et garde alors le dernier : on prend donc le point sur le disque.
    """
    if not chemin:
        raise RuntimeError("Aucun point de contrôle retenu sur la validation.")
    shutil.copytree(
        chemin,
        sortie / "modele",
        ignore=shutil.ignore_patterns(
            "trainer_state.json",
            "training_args.bin",
            "rng_state*.pth",
            "optimizer.pt",
            "scheduler.pt",
            "scaler.pt",
        ),
    )
    return int(Path(chemin).name.rsplit("-", 1)[-1])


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
    etapes = min(etapes_par_epoch, reglages.pas_max or etapes_par_epoch)
    pas_evaluation = max(1, etapes // reglages.evaluations_par_epoch)
    mlflow = importlib.util.find_spec("mlflow") is not None
    return {
        "output_dir": str(sortie / "points"),
        "num_train_epochs": reglages.epochs,
        "max_steps": reglages.pas_max or -1,
        "learning_rate": reglages.taux,
        "per_device_train_batch_size": reglages.questions_par_pas,
        "per_device_eval_batch_size": reglages.questions_par_pas,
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
    colonnes_val: dict[str, list[str]],
) -> dict:
    """Entraîne le reranker et enregistre le meilleur point sur la validation.

    colonnes_val donne la perte de validation (mêmes groupes que l'entraînement) ;
    le point retenu reste choisi sur le MRR@10 des candidats de la recherche.
    """
    # Imports lourds : chargés seulement pour un vrai entraînement.
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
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
    evaluateur = evaluateur_validation(validation)
    # Pendant l'entraînement, les évaluations passent par l'autocast bf16 d'accelerate :
    # le score du modèle de base est calculé de la même façon pour rester comparable.
    with torch.autocast(
        device_type=peripherique,
        dtype=torch.bfloat16,
        enabled=peripherique == "cuda",
    ):
        score_initial = float(evaluateur(modele)[METRIQUE.removeprefix("eval_")])
    entraineur = CrossEncoderTrainer(
        model=modele,
        args=CrossEncoderTrainingArguments(**args),
        train_dataset=Dataset.from_dict(colonnes),
        eval_dataset=Dataset.from_dict(colonnes_val) if colonnes_val["query"] else None,
        loss=perte,
        evaluator=evaluateur,
    )
    entraineur.train()
    etat = entraineur.state
    etape = conserver_meilleur_point(etat.best_model_checkpoint, sortie)
    shutil.rmtree(sortie / "points", ignore_errors=True)
    return {
        "parametres_entraines": entraines,
        "parametres_total": total,
        "score_val_initial": score_initial,
        "meilleur_score": etat.best_metric,
        "meilleure_etape": etape,
        "etapes": etat.global_step,
        "historique": etat.log_history,
    }


def entrainer(
    exemples: list[dict],
    candidats_val: Callable[[list[dict]], list[tuple[dict, list[Document]]]],
    reglages: Reglages | None = None,
    essai_technique: bool = False,
    suivi: Callable[[str], None] = print,
) -> Path:
    """Entraîne une nouvelle version et renvoie son dossier.

    candidats_val renvoie, pour les exemples de validation présents dans l'index, les
    20 candidats de la recherche (voir evaluate.collecter_candidats).
    """
    reglages = reglages or Reglages()
    parties = exemples_par_partie(exemples, essai_technique)
    if not parties["train"] or not parties["val"]:
        raise ValueError(
            "Pas assez d'exemples validés en train et en val : lancez d'abord "
            "uv run maintidoc-dataset verifier, ou --essai-technique pour un essai "
            "sur les exemples non vérifiés."
        )
    # Figé au lancement : un commit pendant l'entraînement ne réécrit pas la provenance.
    depot = etat_depot()
    exiger_propre(depot, essai_technique)
    colonnes, ignores = colonnes_entrainement(parties["train"])
    colonnes_val, _ = colonnes_entrainement(parties["val"])
    # Avant de créer la version : un service injoignable ne laisse pas de dossier vide.
    validation = echantillons_validation(candidats_val(parties["val"]))
    if not validation:
        raise ValueError(
            "Aucune question de validation ne porte sur un passage de l'index actif."
        )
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
    resultat = _lancer(colonnes, validation, args, reglages, sortie, colonnes_val)
    fin = datetime.now(timezone.utc)
    depasse = resultat["meilleur_score"] > resultat["score_val_initial"]
    if not depasse:
        suivi(
            "Attention : aucun point ne dépasse le modèle de base sur la validation "
            f"({resultat['score_val_initial']:.4f})."
        )
    vus = parties["train"] + parties["val"]
    fiche = {
        "version": version,
        "essai_technique": essai_technique,
        "modele_de_base": config.RERANKER_MODEL,
        "reglages": asdict(reglages),
        "arguments": args,
        "empreinte": empreinte(vus),
        "empreinte_test": empreinte(parties["test"]),
        # L'évaluation écarte tout exemple de test qui partage l'un de ces identifiants.
        "vus": {
            "ids": sorted(e["id"] for e in vus),
            "elements": sorted(e["element"] for e in vus),
            "groupes": sorted(e["groupe"] for e in vus),
        },
        "exemples": {partie: len(liste) for partie, liste in parties.items()}
        | {"ignores": ignores},
        **depot,
        "debut": debut.isoformat(timespec="seconds"),
        "fin": fin.isoformat(timespec="seconds"),
        "duree_minutes": round((fin - debut).total_seconds() / 60, 1),
        **resultat,
        "courbe_par_epoch": courbe_par_epoch(
            resultat.get("historique", []), ("eval_loss", METRIQUE)
        ),
        "depasse_la_base": depasse,
    }
    (sortie / "entrainement.json").write_text(
        json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return sortie
