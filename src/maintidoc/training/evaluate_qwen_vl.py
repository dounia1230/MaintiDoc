"""Évaluation de Qwen2.5-VL sur la partie test de l'export LLaMA-Factory (L2.5, VLM).

Trois configurations répondent à chaque conversation de test, avec l'invite de
l'entraînement : Qwen2.5-VL-3B de base, le même avec nos adaptateurs LoRA, et
Qwen2.5-VL-7B de base, tous en 4 bits, en génération gloutonne.

Mesures, par configuration (une sortie invalide compte comme un échec, sauf pour le
refus à tort, mesuré sur les seules sorties valides) :
- JSON valide : toute la sortie est un objet conforme à ReponseDocumentaire, le schéma de
  l'API ; un bloc ```json autour est toléré, une phrase autour ne l'est pas ;
- citation correcte : question avec réponse dont le fichier et la page attendus sont
  cités ; précision des citations : part des sources citées qui sont attendues ;
- langue respectée : le champ reponse est dans la langue de la question ;
- clarification correcte : question sans réponse dans les extraits, sans source citée
  et avec une clarification ;
- refus à tort : question avec réponse, sortie valide, mais aucune source citée.

Lancement : uv run python -m maintidoc.training.evaluate_qwen_vl --help
"""

import argparse
import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from maintidoc.api.schemas import ReponseDocumentaire
from maintidoc.models.qwen_vl import (
    PIXELS_MAX,
    charger_processeur,
    charger_qwen_vl,
    ouvrir_image,
)
from maintidoc.training.vlm import conversation

CONFIGURATIONS = {
    "3b": "Qwen2.5-VL-3B de base",
    "3b-lora": "Qwen2.5-VL-3B + LoRA",
    "7b": "Qwen2.5-VL-7B de base",
}
MODELE_3B = "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"
MODELE_7B = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"
COLONNES = (
    ("json_valide", "JSON valide"),
    ("citation_correcte", "Citation correcte"),
    ("precision_citations", "Précision des citations"),
    ("langue_respectee", "Langue respectée"),
    ("clarification_correcte", "Clarification correcte (introuvable)"),
    ("refus_a_tort", "Refus à tort"),
)
# Mots-outils fréquents et propres à chaque langue ; « a », « on » et « en » sont exclus,
# car ils existent dans les deux.
MOTS = {
    "fr": frozenset(
        "le la les des du de un une et est sont pour dans sur avec pas que qui vous "
        "votre vos ce cette ces il elle au aux ne se ou par plus à où être été".split()
    ),
    "en": frozenset(
        "the an and is are for in with not that which you your this these it to of be "
        "or by can from at do does was were will should".split()
    ),
}
CLOTURE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.DOTALL)


def langue_du_texte(texte: str) -> str | None:
    """fr ou en selon les mots-outils ; None si rien ne départage."""
    mots = re.findall(r"[a-zàâäçéèêëîïôöùûüÿœ]+", texte.lower())
    fr = sum(mot in MOTS["fr"] for mot in mots)
    en = sum(mot in MOTS["en"] for mot in mots)
    if fr == en:
        return None
    return "fr" if fr > en else "en"


def analyser_reponse(texte: str) -> ReponseDocumentaire | None:
    """La réponse validée par le schéma de l'API, ou None."""
    texte = texte.strip()
    if correspondance := CLOTURE.match(texte):
        texte = correspondance.group(1).strip()
    try:
        return ReponseDocumentaire.model_validate_json(texte)
    except ValidationError:
        return None


def noter(texte: str, reference: dict) -> dict:
    """Mesures d'une sortie ; None quand une mesure ne s'applique pas à la question."""
    analyse = analyser_reponse(texte)
    introuvable = reference["introuvable"]
    attendues = {tuple(citation) for citation in reference["citations"]}
    citees = {(s.source, s.page) for s in analyse.sources} if analyse else set()
    sans_source = analyse is not None and not analyse.sources
    return {
        "json_valide": analyse is not None,
        "citation_correcte": None
        if introuvable
        else (analyse is not None and attendues <= citees),
        "citations_predites": None if introuvable else len(citees),
        "citations_justes": None if introuvable else len(citees & attendues),
        "langue_respectee": analyse is not None
        and langue_du_texte(analyse.reponse) == reference["langue"],
        "refus_a_tort": None if introuvable or analyse is None else sans_source,
        "clarification_correcte": (
            sans_source and bool((analyse.clarification or "").strip())
        )
        if introuvable
        else None,
    }


def charger_test(export: Path) -> tuple[list[dict], dict]:
    """Conversations de test, leurs références et la provenance de l'export."""
    fichier = export / "maintidoc_test.json" if export.is_dir() else export
    if not fichier.is_file():
        raise ValueError(
            f"Test introuvable : {fichier}. Lancez uv run maintidoc-dataset exporter "
            "(--essai-technique pour un essai)."
        )
    chemin_meta = fichier.with_name(fichier.name.replace("maintidoc_", "metadonnees_"))
    if not chemin_meta.is_file():
        raise ValueError(
            f"Métadonnées absentes ({chemin_meta.name}) : relancez uv run "
            "maintidoc-dataset exporter (--essai-technique pour un essai)."
        )
    entrees = json.loads(fichier.read_text(encoding="utf-8"))
    metadonnees = json.loads(chemin_meta.read_text(encoding="utf-8"))
    if len(entrees) != len(metadonnees):
        raise ValueError(
            "Conversations et métadonnées ne correspondent pas : relancez "
            "uv run maintidoc-dataset exporter."
        )
    provenance = fichier.parent / "export.json"
    export_info = (
        json.loads(provenance.read_text(encoding="utf-8"))
        if provenance.is_file()
        else {}
    )
    questions = []
    for entree, meta in zip(entrees, metadonnees):
        messages, images = conversation(entree, fichier.parent)
        attendu = ReponseDocumentaire.model_validate_json(
            entree["messages"][-1]["content"]
        )
        questions.append(
            {
                "id": meta["id"],
                "langue": meta["langue"],
                "famille": meta["famille"],
                "type": meta["type"],
                "messages": messages,
                "images": images,
                "reference": {
                    "langue": meta["langue"],
                    "introuvable": not attendu.sources,
                    "citations": [[s.source, s.page] for s in attendu.sources],
                },
            }
        )
    return questions, export_info


def _moyenne(valeurs: list) -> float | None:
    valeurs = [v for v in valeurs if v is not None]
    return sum(valeurs) / len(valeurs) if valeurs else None


def agreger(lignes: list[dict]) -> dict[str, dict]:
    """Taux par configuration ; None quand aucune question n'est concernée."""
    agregat = {}
    for cle in dict.fromkeys(ligne["configuration"] for ligne in lignes):
        membres = [ligne for ligne in lignes if ligne["configuration"] == cle]
        predites = sum(m["citations_predites"] or 0 for m in membres)
        justes = sum(m["citations_justes"] or 0 for m in membres)
        agregat[cle] = {
            "n": len(membres),
            "avec_reponse": sum(not m["introuvable"] for m in membres),
            "introuvables": sum(m["introuvable"] for m in membres),
            "precision_citations": justes / predites if predites else None,
            **{
                mesure: _moyenne([m[mesure] for m in membres])
                for mesure, _ in COLONNES
                if mesure != "precision_citations"
            },
        }
    return agregat


def _pourcentage(valeur: float | None) -> str:
    return "—" if valeur is None else f"{100 * valeur:.1f} %".replace(".", ",")


def tableau_markdown(agregat: dict[str, dict]) -> str:
    entete = ["Configuration", "n"] + [titre for _, titre in COLONNES]
    lignes = ["| " + " | ".join(entete) + " |", "|" + " --- |" * len(entete)]
    for cle, resume in agregat.items():
        cellules = [CONFIGURATIONS[cle], str(resume["n"])]
        cellules += [_pourcentage(resume[mesure]) for mesure, _ in COLONNES]
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def _generer_lot(reseau, processeur, questions: list[dict], max_nouveaux: int):
    import torch

    textes = [
        processeur.apply_chat_template(
            q["messages"][:-1], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    images = [ouvrir_image(image) for q in questions for image in q["images"]]
    entrees = processeur(
        text=textes, images=images or None, padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        sorties = reseau.generate(
            **entrees, max_new_tokens=max_nouveaux, do_sample=False
        )
    nouveaux = sorties[:, entrees["input_ids"].shape[1] :]
    return processeur.batch_decode(nouveaux, skip_special_tokens=True)


def _generer(
    cle: str,
    options: argparse.Namespace,
    questions: list[dict],
    suivi: Callable[[str], None],
) -> list[str]:
    """Charge une configuration, génère toutes les réponses puis libère le GPU."""
    import gc

    import torch

    modele = options.modele_7b if cle == "7b" else options.modele_3b
    adaptateur = options.adaptateur if cle == "3b-lora" else None
    processeur = charger_processeur(modele, options.max_pixels)
    processeur.tokenizer.padding_side = "left"  # la génération prolonge à droite
    reseau = charger_qwen_vl(modele, adaptateur, suivi)
    reseau.eval()
    # Lots de longueurs voisines : moins de remplissage.
    ordre = sorted(
        range(len(questions)),
        key=lambda i: len(questions[i]["messages"][1]["content"][-1]["text"]),
    )
    textes, lot, fait = [None] * len(questions), options.lot, 0
    while fait < len(ordre):
        indices = ordre[fait : fait + lot]
        try:
            sorties = _generer_lot(
                reseau,
                processeur,
                [questions[i] for i in indices],
                options.max_nouveaux,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if lot == 1:
                raise
            lot = max(1, lot // 2)
            suivi(f"Mémoire GPU insuffisante : lots de {lot} conversation(s).")
            continue
        for i, texte in zip(indices, sorties):
            textes[i] = texte
        fait += len(indices)
        suivi(f"{CONFIGURATIONS[cle]} : {fait}/{len(questions)}")
    del reseau
    gc.collect()
    torch.cuda.empty_cache()
    return textes


def _empreinte_fichier(chemin: Path) -> str | None:
    return hashlib.sha256(chemin.read_bytes()).hexdigest() if chemin.is_file() else None


def analyseur() -> argparse.ArgumentParser:
    analyse = argparse.ArgumentParser(
        prog="python -m maintidoc.training.evaluate_qwen_vl",
        description="Compare Qwen2.5-VL 3B, 3B + LoRA et 7B sur le test de l'export.",
    )
    analyse.add_argument(
        "--export", required=True, help="dossier d'export ou maintidoc_test.json"
    )
    analyse.add_argument("--adaptateur", help="dossier des adaptateurs LoRA (3b-lora)")
    analyse.add_argument("--out", default="outputs/evaluation-qwen-vl")
    analyse.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGURATIONS),
        default=list(CONFIGURATIONS),
    )
    analyse.add_argument("--modele_3b", default=MODELE_3B)
    analyse.add_argument("--modele_7b", default=MODELE_7B)
    analyse.add_argument("--max_nouveaux", type=int, default=512)
    analyse.add_argument("--lot", type=int, default=4, help="conversations par lot")
    analyse.add_argument("--limite", type=int, help="premières questions seulement")
    analyse.add_argument("--max_pixels", type=int, default=PIXELS_MAX)
    return analyse


def _rapport(resultat: dict, agregat: dict) -> str:
    avertissement = (
        "> **Essai technique** : exemples non vérifiés, et adaptateur entraîné sur ces "
        "exemples. Ces chiffres valident la chaîne ; ils ne servent pas au rapport.\n\n"
        if resultat["essai_technique"]
        else ""
    )
    modeles = ", ".join(
        f"{CONFIGURATIONS[cle]} : `{r['modele']}`"
        + (f" + `{r['adaptateur']}`" if r["adaptateur"] else "")
        for cle, r in resultat["configurations"].items()
    )
    return (
        f"## Évaluation de Qwen2.5-VL sur la partie test\n\n{avertissement}"
        f"Questions : {resultat['questions']} ({resultat['avec_reponse']} avec la "
        f"réponse dans les extraits, {resultat['introuvables']} sans). Même invite "
        "qu'à l'entraînement, génération gloutonne, modèles en 4 bits.\n\n"
        f"{tableau_markdown(agregat)}\n\n"
        "- **JSON valide** : sortie conforme au schéma `ReponseDocumentaire` de l'API.\n"
        "- **Citation correcte** : fichier et page attendus cités (questions avec "
        "réponse). **Précision des citations** : part des sources citées qui sont "
        "attendues.\n"
        "- **Langue respectée** : champ `reponse` dans la langue de la question "
        "(détection par mots-outils).\n"
        "- **Clarification correcte** : aucune source et une clarification, sur les "
        "questions sans réponse. **Refus à tort** : aucune source citée alors que la "
        "réponse est dans les extraits, sur les sorties valides (— s'il n'y en a "
        "aucune).\n"
        "- Une sortie invalide compte comme un échec pour les autres mesures.\n\n"
        f"Modèles : {modeles}. Empreinte du test : `{resultat['empreinte_test'][:12]}`.\n"
    )


def evaluer(options: argparse.Namespace, suivi: Callable[[str], None] = print) -> Path:
    """Génère, note et écrit evaluation.json et evaluation.md dans --out."""
    if "3b-lora" in options.configs and not options.adaptateur:
        raise ValueError(
            "La configuration 3b-lora demande --adaptateur (dossier des adaptateurs LoRA)."
        )
    questions, export = charger_test(Path(options.export))
    if options.limite:
        questions = questions[: options.limite]
    empreinte_test = hashlib.sha256(
        json.dumps(
            [[q["id"], q["messages"]] for q in questions],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    sortie = Path(options.out)
    (sortie / "generations").mkdir(parents=True, exist_ok=True)
    lignes, configurations = [], {}
    for cle in options.configs:
        lora = cle == "3b-lora"
        reglages = {
            "modele": options.modele_7b if cle == "7b" else options.modele_3b,
            "adaptateur": str(options.adaptateur) if lora else None,
            "empreinte_adaptateur": _empreinte_fichier(
                Path(options.adaptateur) / "adapter_model.safetensors"
            )
            if lora
            else None,
            "empreinte_test": empreinte_test,
            "max_nouveaux": options.max_nouveaux,
            "max_pixels": options.max_pixels,
        }
        configurations[cle] = reglages
        chemin = sortie / "generations" / f"{cle}.json"
        precedent = (
            json.loads(chemin.read_text(encoding="utf-8")) if chemin.is_file() else None
        )
        if precedent and precedent["reglages"] == reglages:
            textes = precedent["textes"]
            suivi(f"{CONFIGURATIONS[cle]} : générations reprises de {chemin}.")
        else:
            debut = time.monotonic()
            textes = _generer(cle, options, questions, suivi)
            chemin.write_text(
                json.dumps(
                    {
                        "reglages": reglages,
                        "duree_s": round(time.monotonic() - debut),
                        "textes": textes,
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
        for question, texte in zip(questions, textes):
            lignes.append(
                {
                    "configuration": cle,
                    "id": question["id"],
                    "langue": question["langue"],
                    "famille": question["famille"],
                    "type": question["type"],
                    "introuvable": question["reference"]["introuvable"],
                    "texte": texte,
                    **noter(texte, question["reference"]),
                }
            )
    agregat = agreger(lignes)
    introuvables = sum(q["reference"]["introuvable"] for q in questions)
    resultat = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "export": export,
        "essai_technique": bool(export.get("essai_technique", False)),
        "questions": len(questions),
        "avec_reponse": len(questions) - introuvables,
        "introuvables": introuvables,
        "empreinte_test": empreinte_test,
        "configurations": configurations,
        "agregat": agregat,
        "lignes": lignes,
    }
    (sortie / "evaluation.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (sortie / "evaluation.md").write_text(_rapport(resultat, agregat), encoding="utf-8")
    return sortie


def main(argv: list[str] | None = None) -> None:
    options = analyseur().parse_args(argv)
    try:
        sortie = evaluer(options)
    except KeyboardInterrupt:
        raise SystemExit("Interrompu.") from None
    except (ValueError, RuntimeError) as erreur:
        raise SystemExit(str(erreur)) from erreur
    print((sortie / "evaluation.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
