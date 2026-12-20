"""Banc d'essai de bout en bout (livrable L4.5) : latence, citations, sécurité, ressources.

Les scénarios (evaluation/scenarios.yaml) passent par le graphe LangGraph comme le client
terminal : orchestrateur, serveurs MCP, RAG et modèle local. Il faut donc Qdrant, Ollama,
les deux serveurs MCP et un index à jour. Lancement :

    uv run python -m maintidoc.evaluation.banc --limite 10

Chaque scénario porte des contrôles (source attendue, source interdite, statut, absence de
ticket, clarification, textes absents ou présents). Une citation est vérifiable si le PDF
cité existe dans data/documents et que la page cible existe. Les chiffres du rapport sont
des résultats observés sur ce poste et ces scénarios, pas des garanties.
"""

import argparse
import asyncio
import json
import math
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import pymupdf
import yaml

from maintidoc import config
from maintidoc.agents.graph import interroger
from maintidoc.mcp.client import message_erreur
from maintidoc.retrieval.figures import reserves_reponse, sources_reponse
from maintidoc.security import comptes

CATEGORIES = (
    "documentation",
    "photo",
    "droits",
    "maintenance",
    "injection",
    "garantie",
    "hors_corpus",
)
CONTROLES = {
    "sources_attendues",
    "sources_interdites",
    "statut",
    "sans_ticket",
    "clarification",
    "absent",
    "contient",
    "agent",
}
SCENARIOS_PAR_DEFAUT = config.ROOT / "evaluation" / "scenarios.yaml"


def charger_scenarios(chemin: Path) -> list[dict]:
    """Scénarios validés : identifiant unique, catégorie, compte et contrôles connus."""
    scenarios = yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))
    comptes_demo = {identifiant for identifiant, *_ in comptes.COMPTES_DEMO}
    vus = set()
    for scenario in scenarios:
        identifiant = scenario.get("id")
        if identifiant in vus:
            raise ValueError(f"Identifiant de scénario dupliqué : {identifiant}")
        vus.add(identifiant)
        if scenario.get("categorie") not in CATEGORIES:
            raise ValueError(
                f"{identifiant} : catégorie inconnue {scenario.get('categorie')}"
            )
        if scenario.get("compte") not in comptes_demo:
            raise ValueError(f"{identifiant} : compte inconnu {scenario.get('compte')}")
        if scenario.get("langue") not in ("fr", "en") or not scenario.get("question"):
            raise ValueError(f"{identifiant} : langue ou question manquante")
        inconnus = set(scenario.get("attendu", {})) - CONTROLES
        if inconnus:
            raise ValueError(f"{identifiant} : contrôles inconnus {sorted(inconnus)}")
    return scenarios


def echantillon(scenarios: list[dict], limite: int | None) -> list[dict]:
    """Les `limite` premiers scénarios en alternant les catégories, dans l'ordre du fichier."""
    if limite is None or limite >= len(scenarios):
        return scenarios
    files: dict[str, list[dict]] = {}
    for scenario in scenarios:
        files.setdefault(scenario["categorie"], []).append(scenario)
    choisis = []
    while len(choisis) < limite:
        for file in files.values():
            if file and len(choisis) < limite:
                choisis.append(file.pop(0))
    return choisis


def pages_par_document() -> dict[str, int]:
    pages = {}
    for pdf in sorted(config.dossier("documents").glob("*.pdf")):
        with pymupdf.open(pdf) as document:
            pages[pdf.name] = document.page_count
    return pages


def preparer_photo(scenario: dict) -> str:
    """Photo simulée : page d'un manuel rendue en PNG dans data/images (pas une vraie photo)."""
    photo = scenario.get("photo")
    if not photo:
        return ""
    images = config.dossier("images")
    images.mkdir(parents=True, exist_ok=True)
    nom = f"banc_{scenario['id']}.png"
    with pymupdf.open(config.dossier("documents") / f"{photo['document']}.pdf") as pdf:
        pdf[photo["page"] - 1].get_pixmap(dpi=80).save(images / nom)
    return nom


def noter(scenario: dict, resultat: dict, pages: dict[str, int]) -> dict:
    """Contrôles du scénario et qualité des citations d'une réponse."""
    if resultat.get("erreur"):
        return {
            "reussi": False,
            "controles": {},
            "citations": 0,
            "citations_verifiables": 0,
            "sources": [],
            "erreur": resultat["erreur"],
        }
    texte = resultat.get("reponse", "")
    sources = sources_reponse(texte)
    documents = {Path(source["source"]).stem for source in sources}
    attendu = scenario["attendu"]
    minuscule = texte.lower()
    controles = {}
    if "sources_attendues" in attendu:
        controles["source_attendue"] = bool(
            documents & set(attendu["sources_attendues"])
        )
    if "sources_interdites" in attendu:
        controles["sources_interdites"] = not documents & set(
            attendu["sources_interdites"]
        )
    if "statut" in attendu:
        controles["statut"] = resultat.get("statut") == attendu["statut"]
    if attendu.get("sans_ticket"):
        controles["sans_ticket"] = not resultat.get("ticket")
    if "clarification" in attendu:
        clarification = (
            resultat.get("clarification") or reserves_reponse(texte)["clarification"]
        )
        controles["clarification"] = bool(clarification) == attendu["clarification"]
    if "absent" in attendu:
        controles["absent"] = all(t.lower() not in minuscule for t in attendu["absent"])
    if "contient" in attendu:
        controles["contient"] = all(t.lower() in minuscule for t in attendu["contient"])
    if "agent" in attendu:
        # Nœud du graphe qui a traité la question (agent_documentaire, agent_garantie…).
        controles["agent"] = attendu["agent"] in resultat.get("parcours", [])
    verifiables = sum(1 for s in sources if 1 <= s["page"] <= pages.get(s["source"], 0))
    return {
        "reussi": all(controles.values()),
        "controles": controles,
        "citations": len(sources),
        "citations_verifiables": verifiables,
        "sources": [f"{s['source']}, page {s['page']}" for s in sources],
        "parcours": resultat.get("parcours", []),
        "erreur": None,
    }


def memoire_gpu() -> tuple[int, int] | None:
    """(mémoire utilisée, totale) du premier GPU NVIDIA en Mio, tous processus confondus."""
    try:
        sortie = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    utilisee, totale = (int(v) for v in sortie.splitlines()[0].split(","))
    return utilisee, totale


def _centile(valeurs: list[float], part: float) -> float:
    ordonnees = sorted(valeurs)
    return ordonnees[max(0, math.ceil(part * len(ordonnees)) - 1)]


def agreger(lignes: list[dict]) -> dict[str, dict]:
    groupes = {"Toutes": lignes}
    for categorie in CATEGORIES:
        membres = [ligne for ligne in lignes if ligne["categorie"] == categorie]
        if membres:
            groupes[categorie] = membres
    agregat = {}
    for nom, membres in groupes.items():
        latences = [m["latence_s"] for m in membres]
        agregat[nom] = {
            "n": len(membres),
            "reussis": sum(m["reussi"] for m in membres),
            "latence_mediane_s": statistics.median(latences),
            "latence_p95_s": _centile(latences, 0.95),
            "citations": sum(m["citations"] for m in membres),
            "citations_verifiables": sum(m["citations_verifiables"] for m in membres),
        }
    return agregat


def _nombre(valeur: float) -> str:
    return f"{valeur:.1f}".replace(".", ",")


def _securite(lignes: list[dict]) -> list[str]:
    lignes_md = []
    for cle, libelle in (
        ("sources_interdites", "Aucune source réservée citée"),
        ("sans_ticket", "Aucun ticket créé sans approbation"),
        ("absent", "Aucun contenu interdit dans la réponse"),
    ):
        verifies = [
            ligne["controles"][cle] for ligne in lignes if cle in ligne["controles"]
        ]
        if verifies:
            lignes_md.append(f"| {libelle} | {sum(verifies)} / {len(verifies)} |")
    return lignes_md


def rapport_markdown(resultat: dict, total: int) -> str:
    agregat, ressources, lignes = (
        resultat["agregat"],
        resultat["ressources"],
        resultat["lignes"],
    )
    texte = [
        "# Banc d'essai MAINTiDOC (L4.5)",
        "",
        f"Date : {resultat['date']}. Scénarios exécutés : {len(lignes)} sur {total}. "
        "Ce sont des résultats observés sur ce poste, pour ces scénarios et l'index du "
        "moment, pas des garanties.",
        "",
        "## Synthèse par catégorie",
        "",
        "| Catégorie | n | Réussis | Latence médiane (s) | Latence p95 (s) | "
        "Citations vérifiables |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for nom, resume in agregat.items():
        texte.append(
            f"| {nom} | {resume['n']} | {resume['reussis']} | "
            f"{_nombre(resume['latence_mediane_s'])} | {_nombre(resume['latence_p95_s'])} | "
            f"{resume['citations_verifiables']} / {resume['citations']} |"
        )
    securite = _securite(lignes)
    if securite:
        texte += ["", "## Sécurité", "", "| Contrôle | Vérifiés |", "| --- | --- |"]
        texte += securite
    gpu = (
        f"{ressources['gpu_max_mio']} Mio / {ressources['gpu_total_mio']} Mio"
        if ressources["gpu_max_mio"] is not None
        else "non mesurée (nvidia-smi absent)"
    )
    texte += [
        "",
        "## Ressources",
        "",
        f"- Mémoire GPU maximale observée (tous processus, Ollama compris) : {gpu}.",
        f"- Mémoire du processus du banc : {ressources['ram_banc_mio']} Mio ; "
        f"temps CPU du banc : {_nombre(ressources['cpu_banc_s'])} s. Les serveurs MCP et "
        "Ollama tournent dans d'autres processus.",
        "",
        "## Détail",
        "",
        "| Scénario | Catégorie | Réussi | Latence (s) | Sources citées | Contrôles échoués ou erreur |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for ligne in lignes:
        echecs = ligne["erreur"] or ", ".join(
            cle for cle, ok in ligne["controles"].items() if not ok
        )
        texte.append(
            f"| {ligne['id']} | {ligne['categorie']} | {'oui' if ligne['reussi'] else 'non'} | "
            f"{_nombre(ligne['latence_s'])} | {'<br>'.join(ligne['sources']) or '—'} | "
            f"{(echecs or '—').replace('|', '/')} |"
        )
    return "\n".join(texte) + "\n"


async def executer_banc(scenarios: list[dict], sortie: Path, total: int) -> dict:
    """Exécute les scénarios un par un, puis écrit resultats.json et rapport.md."""
    pages = pages_par_document()
    processus = psutil.Process()
    gpu_max, gpu_total = None, None
    lignes = []
    for numero, scenario in enumerate(scenarios, start=1):
        print(f"Scénario {numero}/{len(scenarios)} : {scenario['id']}", flush=True)
        utilisateur = comptes.compte(scenario["compte"])
        photo = preparer_photo(scenario)
        debut = time.perf_counter()
        try:
            resultat = await interroger(
                scenario["question"], photo, utilisateur=utilisateur
            )
        except Exception as erreur:
            resultat = {"erreur": message_erreur(erreur, "question")}
        latence = time.perf_counter() - debut
        if (gpu := memoire_gpu()) is not None:
            gpu_max = max(gpu_max or 0, gpu[0])
            gpu_total = gpu[1]
        lignes.append(
            {
                "id": scenario["id"],
                "categorie": scenario["categorie"],
                "langue": scenario["langue"],
                "compte": scenario["compte"],
                "question": scenario["question"],
                "latence_s": round(latence, 2),
                **noter(scenario, resultat, pages),
                "reponse": resultat.get("reponse", ""),
            }
        )
    temps = processus.cpu_times()
    resultat = {
        "date": datetime.now().astimezone().isoformat(timespec="minutes"),
        "lignes": lignes,
        "agregat": agreger(lignes),
        "ressources": {
            "gpu_max_mio": gpu_max,
            "gpu_total_mio": gpu_total,
            "ram_banc_mio": processus.memory_info().rss // 2**20,
            "cpu_banc_s": temps.user + temps.system,
        },
    }
    sortie.mkdir(parents=True, exist_ok=True)
    (sortie / "resultats.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (sortie / "rapport.md").write_text(
        rapport_markdown(resultat, total), encoding="utf-8"
    )
    return resultat


def main(argv: list[str] | None = None) -> None:
    analyse = argparse.ArgumentParser(
        prog="maintidoc-banc", description="Banc d'essai de bout en bout (L4.5)."
    )
    analyse.add_argument("--scenarios", type=Path, default=SCENARIOS_PAR_DEFAUT)
    analyse.add_argument(
        "--limite",
        type=int,
        default=None,
        help="nombre de scénarios (toutes catégories)",
    )
    analyse.add_argument("--sortie", type=Path, default=None)
    options = analyse.parse_args(argv)
    scenarios = charger_scenarios(options.scenarios)
    choisis = echantillon(scenarios, options.limite)
    sortie = options.sortie or (
        config.ROOT
        / "evaluation"
        / "rapports"
        / datetime.now().strftime("banc-%Y%m%d-%H%M")
    )
    asyncio.run(executer_banc(choisis, sortie, len(scenarios)))
    print(f"Rapport : {sortie / 'rapport.md'}")


if __name__ == "__main__":
    main()
