"""Commande maintidoc-dataset : générer, compléter, vérifier et exporter le jeu d'adaptation."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

from maintidoc import config
from maintidoc.retrieval.vector_store import base_documentaire, etat_index
from maintidoc.training import evaluate, exports, train, verification
from maintidoc.training.dataset import (
    chemin_ecartes,
    chemin_exemples,
    ecrire_exemples,
    generer_lot,
    groupes_quasi_doublons,
    lire_exemples,
    lisible_par_tous,
)
from maintidoc.training.negatifs import (
    ajouter_ecartes,
    completer_negatifs,
    preparer_corpus,
)

# Erreurs de connexion d'Ollama (httpx pour le chat, ConnectionError pour les
# embeddings) et de Qdrant : le travail enregistré reste valable.
SERVICE_INJOIGNABLE = (httpx.TransportError, ConnectionError, ResponseHandlingException)
REPRISE = (
    ". Le travail déjà enregistré est conservé ; "
    "relancez la même commande pour reprendre."
)


def lot(texte: str) -> tuple[int, int]:
    """« K/N » : le lot K sur N, avec 1 ≤ K ≤ N."""
    try:
        numero, nombre = (int(partie) for partie in texte.split("/"))
    except ValueError:
        numero, nombre = 0, 0
    if not 1 <= numero <= nombre:
        raise argparse.ArgumentTypeError(
            f"lot invalide : « {texte} » ; attendu K/N, par exemple 1/4"
        )
    return numero, nombre


def _analyseur() -> argparse.ArgumentParser:
    analyseur = argparse.ArgumentParser(
        prog="maintidoc-dataset",
        description="Jeu d'adaptation du reranker : génération, vérification, exports.",
    )
    commandes = analyseur.add_subparsers(dest="commande", required=True)
    generer = commandes.add_parser(
        "generer", help="questions bilingues puis négatifs difficiles"
    )
    generer.add_argument("--famille", required=True, help="famille d'équipements")
    generer.add_argument(
        "--source",
        action="append",
        required=True,
        help="motif de nom de fichier, par exemple « epson* » (répétable)",
    )
    generer.add_argument(
        "--elements",
        type=int,
        default=200,
        help="nombre d'éléments visé pour cette famille et ces sources",
    )
    generer.add_argument(
        "--maintenance",
        action="store_true",
        help="seulement les passages d'entretien, sans Wi-Fi, réseau, pilotes ni numérisation",
    )
    commandes.add_parser("negatifs", help="calcule les négatifs manquants")
    verifier = commandes.add_parser("verifier", help="vérification humaine")
    verifier.add_argument("--par", required=True, help="nom de la personne qui valide")
    verifier.add_argument(
        "--lot", type=lot, help="seulement le lot K sur N, par exemple 1/4"
    )
    verifier.add_argument(
        "--fichier",
        type=Path,
        help="fichier de lot à vérifier au lieu du jeu principal",
    )
    lots = commandes.add_parser(
        "lots", help="un fichier par lot d'exemples à vérifier, pour chaque membre"
    )
    lots.add_argument("--nombre", type=int, required=True, help="nombre de lots")
    lots.add_argument(
        "--dossier", type=Path, help="dossier des lots (data/datasets/reranker/lots)"
    )
    fusion = commandes.add_parser(
        "fusionner", help="reporte dans le jeu les décisions prises dans des lots"
    )
    fusion.add_argument("fichiers", nargs="+", type=Path, help="fichiers de lots")
    hors = commandes.add_parser(
        "rejeter-hors-perimetre",
        help="Wi-Fi, réseau, pilotes, numérisation : garde un échantillon, rejette le reste",
    )
    hors.add_argument("--famille", required=True, help="famille d'équipements")
    hors.add_argument(
        "--garder",
        type=float,
        default=verification.PART_GARDEE,
        help="part gardée pour la vérification (0,10 par défaut)",
    )
    hors.add_argument("--graine", type=int, default=0, help="graine de l'échantillon")
    exporter = commandes.add_parser(
        "exporter", help="exports reranker et LLaMA-Factory"
    )
    exporter.add_argument(
        "--essai-technique",
        action="store_true",
        help="inclut les exemples à vérifier, dans data/datasets/essai-technique/",
    )
    return analyseur


def chemin_verrou() -> Path:
    return chemin_exemples().with_name("exemples.verrou")


@contextmanager
def _verrou():
    """Une seule commande écrit exemples.jsonl à la fois : sinon la dernière écrase l'autre."""
    chemin = chemin_verrou()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    try:
        chemin.open("x").close()
    except FileExistsError:
        raise ValueError(
            "Une commande maintidoc-dataset est déjà en cours sur ce jeu "
            f"({chemin}). Attendez sa fin ; si aucune ne tourne, supprimez ce fichier."
        ) from None
    try:
        yield
    finally:
        chemin.unlink(missing_ok=True)


def _lire_index():
    """Éléments, vecteurs et groupes de quasi-doublons de l'index actif."""
    etat = etat_index()
    if etat is None:
        raise ValueError("Aucun index actif : lancez d'abord uv run maintidoc-index.")
    paires = [
        (element, vecteur)
        for element, vecteur in base_documentaire().documents_et_vecteurs()
        if lisible_par_tous(element)
    ]
    elements = [element for element, _ in paires]
    vecteurs = [vecteur for _, vecteur in paires]
    return etat, elements, vecteurs, groupes_quasi_doublons(elements, vecteurs)


def _completer(elements, groupes) -> int:
    chemin = chemin_exemples()
    exemples = lire_exemples(chemin)
    return completer_negatifs(
        exemples,
        preparer_corpus(elements, groupes),
        base_documentaire(),
        sauvegarder=lambda: ecrire_exemples(chemin, exemples),
        journal=lambda lignes: ajouter_ecartes(chemin_ecartes(), lignes),
    )


def _executer(arguments) -> None:
    if arguments.commande == "generer":
        etat, elements, vecteurs, groupes = _lire_index()
        bilan = generer_lot(
            elements,
            vecteurs,
            arguments.famille,
            arguments.source,
            arguments.elements,
            etat["version"],
            maintenance=arguments.maintenance,
        )
        completes = _completer(elements, groupes)
        print(
            f"Éléments : {bilan['elements']} · exemples ajoutés : {bilan['exemples']} · "
            f"ignorés : {bilan['ignores']} · négatifs calculés : {completes}"
        )
    elif arguments.commande == "negatifs":
        _, elements, _, groupes = _lire_index()
        print(f"Négatifs calculés : {_completer(elements, groupes)}")
    elif arguments.commande == "verifier":
        bilan = verification.verifier(
            arguments.fichier or chemin_exemples(), arguments.par, lot=arguments.lot
        )
        print(
            f"Validés : {bilan['valide']} · rejetés : {bilan['rejete']} · "
            f"passés : {bilan['passe']}"
        )
    elif arguments.commande == "lots":
        if arguments.nombre < 1:
            raise ValueError("--nombre doit valoir au moins 1.")
        dossier = arguments.dossier or chemin_exemples().with_name("lots")
        fichiers = verification.exporter_lots(
            lire_exemples(chemin_exemples()), arguments.nombre, dossier
        )
        for chemin, nombre in fichiers:
            print(f"{chemin} : {nombre} exemples à vérifier")
    elif arguments.commande == "fusionner":
        bilan = verification.fusionner(chemin_exemples(), arguments.fichiers)
        print(
            f"Fusionnés : {bilan['fusionnes']} · déjà présents : {bilan['deja']} · "
            f"conflits : {len(bilan['conflits'])} · inconnus : {len(bilan['inconnus'])} · "
            f"sans verifie_par : {len(bilan['sans_nom'])}"
        )
        for nom, cle in (
            ("Conflits (décision différente déjà enregistrée)", "conflits"),
            ("Inconnus du jeu principal", "inconnus"),
            ("Décisions sans verifie_par, ignorées", "sans_nom"),
        ):
            if bilan[cle]:
                print(f"{nom} : {', '.join(bilan[cle])}")
    elif arguments.commande == "rejeter-hors-perimetre":
        chemin = chemin_exemples()
        exemples = lire_exemples(chemin)
        bilan = verification.rejeter_hors_perimetre(
            exemples, arguments.famille, arguments.garder, arguments.graine
        )
        ecrire_exemples(chemin, exemples)
        print(
            f"Hors périmètre : {bilan['candidats']} · gardés : {bilan['gardes']} · "
            f"rejetés : {bilan['rejetes']}"
        )
    else:
        exemples = lire_exemples(chemin_exemples())
        essai = arguments.essai_technique
        racine = config.dossier("datasets") / ("essai-technique" if essai else "")
        reranker = exports.exporter_reranker(exemples, racine / "reranker", essai)
        llamafactory = exports.exporter_llamafactory(
            exemples, racine / "llamafactory", essai
        )
        print(f"Reranker : {reranker}")
        print(f"LLaMA-Factory : {llamafactory}")


def main(argv: list[str] | None = None) -> None:
    arguments = _analyseur().parse_args(argv)
    # Lecture seule, ou fichier de lot : le jeu principal n'est pas écrit, et les
    # écritures atomiques le gardent cohérent pendant les autres commandes.
    sans_verrou = arguments.commande in ("exporter", "lots") or (
        arguments.commande == "verifier" and arguments.fichier
    )
    try:
        if sans_verrou:
            _executer(arguments)
        else:
            with _verrou():
                _executer(arguments)
    except SERVICE_INJOIGNABLE as erreur:
        raise SystemExit(
            f"Ollama ou Qdrant injoignable : {erreur}{REPRISE}"
        ) from erreur
    except KeyboardInterrupt:
        raise SystemExit(f"Interrompu{REPRISE}") from None
    except (ValueError, RuntimeError) as erreur:
        raise SystemExit(str(erreur)) from erreur


def _analyseur_reranker() -> argparse.ArgumentParser:
    analyseur = argparse.ArgumentParser(
        prog="maintidoc-reranker",
        description="Fine-tuning du reranker et comparaison des trois configurations.",
    )
    commandes = analyseur.add_subparsers(dest="commande", required=True)
    entrainer = commandes.add_parser("entrainer", help="entraîne une nouvelle version")
    entrainer.add_argument(
        "--essai-technique",
        action="store_true",
        help="inclut les exemples non vérifiés ; version « essai-technique-NNN »",
    )
    entrainer.add_argument("--epochs", type=int, default=2)
    entrainer.add_argument(
        "--taux", type=float, default=2e-5, help="taux d'apprentissage"
    )
    entrainer.add_argument(
        "--max-steps",
        type=int,
        dest="pas_max",
        help="arrêt après N pas (essai de la chaîne)",
    )
    evaluer = commandes.add_parser(
        "evaluer", help="nDCG@5 et MRR@10 sur la partie test"
    )
    evaluer.add_argument(
        "--version", required=True, help="par exemple essai-technique-001"
    )
    return analyseur


def _executer_reranker(arguments) -> None:
    if arguments.commande == "entrainer":
        reglages = train.Reglages(
            epochs=arguments.epochs, taux=arguments.taux, pas_max=arguments.pas_max
        )
        exemples = lire_exemples(chemin_exemples())
        _, elements, _, groupes = _lire_index()
        corpus, base = preparer_corpus(elements, groupes), base_documentaire()
        sortie = train.entrainer(
            exemples,
            lambda val: evaluate.collecter_candidats(val, corpus, base),
            reglages,
            arguments.essai_technique,
        )
        print(f"Modèle enregistré : {sortie}")
    else:
        sortie = train.dossier_versions() / arguments.version
        if not (sortie / "entrainement.json").is_file():
            raise ValueError(f"Version introuvable : {sortie}")
        _, elements, _, groupes = _lire_index()
        corpus = preparer_corpus(elements, groupes)
        sortie = evaluate.evaluer_version(
            arguments.version, corpus, base_documentaire()
        )
        print((sortie / "evaluation.md").read_text(encoding="utf-8"))


def main_reranker(argv: list[str] | None = None) -> None:
    arguments = _analyseur_reranker().parse_args(argv)
    try:
        _executer_reranker(arguments)
    except SERVICE_INJOIGNABLE as erreur:
        raise SystemExit(f"Ollama ou Qdrant injoignable : {erreur}") from erreur
    except KeyboardInterrupt:
        raise SystemExit("Interrompu.") from None
    except (ValueError, RuntimeError) as erreur:
        raise SystemExit(str(erreur)) from erreur


if __name__ == "__main__":
    main()
