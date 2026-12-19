"""Comparaison sans reranker, reranker de base et reranker adapté (livrable L2.5).

Pour chaque question de test, la recherche (BM25 + BGE-M3 fusionnés par RRF) renvoie
20 candidats ; chaque configuration les ordonne. Le passage positif, ou l'un de ses
quasi-doublons, est le seul pertinent : absent des 20, la question compte 0.
"""

import json
import math
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from maintidoc import config
from maintidoc.training import train
from maintidoc.training.dataset import chemin_exemples, cle_element, lire_exemples
from maintidoc.training.negatifs import candidats

CANDIDATS = 20
CONFIGURATIONS = ("sans reranker", "reranker de base", "reranker adapté")
COURTS = {
    "sans reranker": "sans",
    "reranker de base": "base",
    "reranker adapté": "adapté",
}

Noteur = Callable[[str, list[str]], list[float]]


def rang_premier_pertinent(cles: list[str], pertinents: set[str]) -> int | None:
    return next((rang for rang, cle in enumerate(cles, 1) if cle in pertinents), None)


def ndcg_a_5(rang: int | None) -> float:
    # Une seule information attendue : l'IDCG vaut 1.
    return 1 / math.log2(rang + 1) if rang is not None and rang <= 5 else 0.0


def mrr_a_10(rang: int | None) -> float:
    return 1 / rang if rang is not None and rang <= 10 else 0.0


def exemples_de_test(exemples: list[dict], fiche: dict) -> tuple[list[dict], int]:
    """Exemples de test jamais vus par cette version, et le nombre d'écartés.

    Une régénération du jeu peut faire passer en test une page qui était en train :
    tout exemple dont l'identifiant, le passage ou le groupe a servi à l'entraînement
    ou au choix du point est écarté.
    """
    vus = fiche.get("vus")
    if vus is None:
        raise ValueError(
            "Cette version n'a pas gardé la trace de ses exemples d'entraînement : "
            "réentraînez-la avant de l'évaluer."
        )
    ids, elements, groupes = (set(vus[c]) for c in ("ids", "elements", "groupes"))
    test = train.exemples_par_partie(exemples, fiche["essai_technique"])["test"]
    gardes = [
        e
        for e in test
        if e["id"] not in ids
        and e["element"] not in elements
        and e["groupe"] not in groupes
    ]
    return gardes, len(test) - len(gardes)


def collecter_candidats(exemples: list[dict], corpus, base, suivi=print) -> list[tuple]:
    """Les 20 candidats de la recherche pour chaque question, et les clés pertinentes."""
    cles = [cle_element(e) for e in corpus.elements]
    par_groupe = {}
    for cle in cles:
        par_groupe.setdefault(corpus.groupes.get(cle, cle), set()).add(cle)
    listes = []
    for numero, exemple in enumerate(exemples, start=1):
        element = exemple["element"]
        if element not in par_groupe.get(corpus.groupes.get(element, element), ()):
            continue  # passage absent de l'index actuel : signalé dans le bilan
        pertinents = par_groupe[corpus.groupes.get(element, element)]
        documents = candidats(exemple["question"], corpus, base, nombre=CANDIDATS)
        listes.append(({**exemple, "pertinents": pertinents}, documents[:CANDIDATS]))
        suivi(f"Recherche : {numero}/{len(exemples)}")
    return listes


def classer(listes: list[tuple], noteurs: dict[str, Noteur | None]) -> list[dict]:
    """Rang du premier pertinent et métriques, pour chaque question et configuration."""
    lignes = []
    for exemple, documents in listes:
        cles = [cle_element(d) for d in documents]
        lignes.append(
            {
                "id": exemple["id"],
                "langue": exemple["langue"],
                "famille": exemple["famille"],
                "type": exemple["type"],
                "recall@20": rang_premier_pertinent(cles, exemple["pertinents"])
                is not None,
                "configurations": {},
            }
        )
    for nom, noter in noteurs.items():
        for ligne, (exemple, documents) in zip(lignes, listes):
            cles = [cle_element(d) for d in documents]
            if noter is not None:
                notes = noter(exemple["question"], [d.page_content for d in documents])
                # Tri stable : à égalité, l'ordre de la recherche est conservé.
                ordre = sorted(range(len(cles)), key=lambda i: -float(notes[i]))
                cles = [cles[i] for i in ordre]
            rang = rang_premier_pertinent(cles, exemple["pertinents"])
            ligne["configurations"][nom] = {
                "rang": rang,
                "ndcg@5": ndcg_a_5(rang),
                "mrr@10": mrr_a_10(rang),
            }
    return lignes


def agreger(lignes: list[dict]) -> dict[str, dict]:
    """Moyennes pour toutes les questions, par langue (fr, en) puis par famille."""
    groupes = {"Toutes": lignes}
    for langue in ("fr", "en"):
        if any(ligne["langue"] == langue for ligne in lignes):
            groupes[langue] = [ligne for ligne in lignes if ligne["langue"] == langue]
    for famille in dict.fromkeys(ligne["famille"] for ligne in lignes):
        groupes[famille] = [ligne for ligne in lignes if ligne["famille"] == famille]
    agregat = {}
    for nom, membres in groupes.items():
        n = len(membres)
        resume = {"n": n, "recall@20": sum(m["recall@20"] for m in membres) / n}
        for configuration in membres[0]["configurations"]:
            resume[configuration] = {
                metrique: sum(
                    m["configurations"][configuration][metrique] for m in membres
                )
                / n
                for metrique in ("ndcg@5", "mrr@10")
            }
        agregat[nom] = resume
    return agregat


def _nombre(valeur: float) -> str:
    return f"{valeur:.3f}".replace(".", ",")


def tableau_markdown(agregat: dict[str, dict]) -> str:
    presentes = [c for c in CONFIGURATIONS if c in next(iter(agregat.values()))]
    entete = ["Groupe", "n", "Recall@20 (recherche)"]
    entete += [f"nDCG@5 {COURTS[c]}" for c in presentes]
    entete += [f"MRR@10 {COURTS[c]}" for c in presentes]
    lignes = ["| " + " | ".join(entete) + " |", "|" + " --- |" * len(entete)]
    for nom, resume in agregat.items():
        cellules = [nom, str(resume["n"]), _nombre(resume["recall@20"])]
        cellules += [_nombre(resume[c]["ndcg@5"]) for c in presentes]
        cellules += [_nombre(resume[c]["mrr@10"]) for c in presentes]
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def noteur(modele: str | Path) -> Noteur:
    """Logits bruts d'un CrossEncoder : l'ordre ne dépend pas de la sigmoïde."""
    import torch
    from sentence_transformers import CrossEncoder

    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = CrossEncoder(str(modele), max_length=512, device=peripherique)

    def noter(question: str, textes: list[str]) -> list[float]:
        return reranker.predict(
            [(question, texte) for texte in textes],
            batch_size=16,
            activation_fn=torch.nn.Identity(),
        ).tolist()

    return noter


def evaluer_version(version: str, corpus, base, suivi=print) -> Path:
    """Évalue une version entraînée et écrit evaluation.json et evaluation.md à côté."""
    sortie = train.dossier_versions() / version
    fiche_chemin = sortie / "entrainement.json"
    if not fiche_chemin.is_file():
        raise ValueError(f"Version introuvable : {sortie}")
    fiche = json.loads(fiche_chemin.read_text(encoding="utf-8"))
    essai = fiche["essai_technique"]
    test, deja_vus = exemples_de_test(lire_exemples(chemin_exemples()), fiche)
    if not test:
        raise ValueError("Aucun exemple de test à évaluer.")
    listes = collecter_candidats(test, corpus, base, suivi)
    suivi("Classement par les rerankers…")
    lignes = classer(
        listes,
        {
            "sans reranker": None,
            "reranker de base": noteur(config.RERANKER_MODEL),
            "reranker adapté": noteur(sortie / "modele"),
        },
    )
    agregat = agreger(lignes)
    exclues = len(test) - len(listes)
    resultat = {
        "version": version,
        "essai_technique": essai,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidats": CANDIDATS,
        "questions": len(test),
        "exclues": exclues,
        "deja_vus": deja_vus,
        "empreinte_test": train.empreinte(test),
        "empreinte_entrainement": fiche["empreinte"],
        "agregat": agregat,
        "lignes": lignes,
    }
    (sortie / "evaluation.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    avertissement = (
        "> **Essai technique** : exemples non vérifiés. Ces chiffres valident la "
        "chaîne d'entraînement et d'évaluation ; ils ne servent pas au rapport.\n\n"
        if essai
        else ""
    )
    texte = (
        f"## Évaluation du reranker, version {version}\n\n{avertissement}"
        f"Questions de test : {len(test)}"
        + (f" (dont {exclues} exclues : passage absent de l'index)" if exclues else "")
        + (
            f" ; {deja_vus} autres écartées, déjà vues à l'entraînement"
            if deja_vus
            else ""
        )
        + ". Pour chaque question, les 20 premiers candidats de la recherche "
        "(BM25 + BGE-M3 fusionnés par RRF) sont reclassés ; une question dont le "
        "passage attendu n'est pas parmi les 20 compte 0.\n\n"
        f"{tableau_markdown(agregat)}\n\n"
        f"Reranker de base : `{config.RERANKER_MODEL}`. Empreinte des exemples de "
        f"test : `{resultat['empreinte_test'][:12]}` ; d'entraînement : "
        f"`{fiche['empreinte'][:12]}`.\n"
    )
    (sortie / "evaluation.md").write_text(texte, encoding="utf-8")
    return sortie
