"""Négatifs difficiles : candidats BM25 et BGE-M3 fusionnés, puis filtrés.

Un faux négatif, c'est-à-dire un passage qui répond à la question mais étiqueté non
pertinent, apprendrait au reranker l'inverse de ce qu'on veut. Les filtres écartent la
même page, les quasi-doublons du positif, les trois premiers rangs et les candidats que
le reranker de base note presque aussi bien que le positif.
"""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from maintidoc.embeddings.text_encoder import embeddings
from maintidoc.retrieval.fusion import fusion_rrf
from maintidoc.retrieval.reranker import noter
from maintidoc.retrieval.retriever import mots, scores_bm25
from maintidoc.training.dataset import DROITS_JEU, cle_element, parties_par_page

NOMBRE_CANDIDATS = 20
RANG_MIN = 4
PART_DU_POSITIF = 0.95
NEGATIFS_MAX = 7
TRANCHE = 10


@dataclass
class Corpus:
    elements: list[Document]
    termes: list[Counter]
    titres: list[set[str]]
    groupes: dict[str, str] = field(default_factory=dict)
    parties: dict[tuple[str, int], str] = field(default_factory=dict)


def preparer_corpus(
    elements: list[Document], groupes: dict[str, str] | None = None
) -> Corpus:
    """Termes BM25 calculés une fois pour toutes les questions d'un lancement."""
    return Corpus(
        elements=elements,
        termes=[Counter(mots(e.page_content)) for e in elements],
        titres=[
            set(mots("\n".join(e.page_content.splitlines()[:5]))) for e in elements
        ],
        groupes=groupes or {},
        parties=parties_par_page(elements, groupes or {}),
    )


def candidats(
    question: str, corpus: Corpus, base, nombre: int = NOMBRE_CANDIDATS
) -> list[Document]:
    """Classement fusionné (RRF) des meilleurs éléments BM25 et BGE-M3."""
    scores = scores_bm25(set(mots(question)), corpus.termes, corpus.titres)
    meilleurs = sorted(
        (i for i, score in enumerate(scores) if score > 0), key=lambda i: -scores[i]
    )[:nombre]
    documents = {}
    lexicaux = []
    for i in meilleurs:
        cle = cle_element(corpus.elements[i])
        documents.setdefault(cle, corpus.elements[i])
        lexicaux.append(cle)
    denses = []
    for document in base.proches(
        embeddings().get_query_embedding(question), nombre=nombre, droits=DROITS_JEU
    ):
        cle = cle_element(document)
        documents.setdefault(cle, document)
        denses.append(cle)
    return [documents[cle] for cle in fusion_rrf([lexicaux, denses])]


def filtrer_negatifs(
    exemple: dict,
    classes: list[Document],
    groupes: dict[str, str] | None = None,
    parties: dict[tuple[str, int], str] | None = None,
) -> tuple[float, list[dict], list[dict]]:
    """Score du positif, négatifs gardés et candidats écartés (pour le journal)."""
    groupes, parties = groupes or {}, parties or {}
    citation = exemple["citation"]
    ecartes, restants = [], []

    def ecarte(document, rang, score, ratio, raison):
        return {
            "exemple": exemple["id"],
            "question": exemple["question"],
            "score_positif": None,
            "texte": document.page_content,
            "fichier": document.metadata["source"],
            "page": document.metadata["page"],
            "rang": rang,
            "score_base": score,
            "ratio": ratio,
            "raison": raison,
        }

    for document in classes:
        cle = cle_element(document)
        if cle == exemple["element"]:
            continue
        if (document.metadata["source"], document.metadata["page"]) == (
            citation["fichier"],
            citation["page"],
        ):
            continue
        # Un passage de val ou de test ne doit pas apparaître dans train.jsonl.
        page = (document.metadata["source"], document.metadata["page"])
        if exemple.get("split") == "train" and parties.get(page, "train") != "train":
            continue
        if groupes.get(cle, cle) == exemple["groupe"]:
            ecartes.append(ecarte(document, None, None, None, "quasi_doublon"))
            continue
        restants.append(document)

    gardes = list(enumerate(restants, start=1))[RANG_MIN - 1 :]
    # Le reranker coûte cher sur CPU : on note par tranches, dans l'ordre des rangs,
    # jusqu'à NEGATIFS_MAX négatifs. Les négatifs gardés sont les mêmes qu'en notant
    # tout ; seuls les candidats jamais notés manquent au journal.
    notes = noter(
        exemple["question"],
        [exemple["positif"]["texte"]] + [d.page_content for _, d in gardes[:TRANCHE]],
    )
    # Notes déjà passées par la sigmoïde : le seuil compare des probabilités.
    score_positif, notes, negatifs = notes[0], notes[1:], []
    for debut in range(0, len(gardes), TRANCHE):
        tranche = gardes[debut : debut + TRANCHE]
        if debut:
            if len(negatifs) >= NEGATIFS_MAX:
                break
            notes = noter(exemple["question"], [d.page_content for _, d in tranche])
        for (rang, document), score in zip(tranche, notes):
            if score >= PART_DU_POSITIF * score_positif:
                ratio = score / score_positif if score_positif else None
                ecartes.append(ecarte(document, rang, score, ratio, "score"))
            elif len(negatifs) < NEGATIFS_MAX:
                negatifs.append(
                    {
                        "texte": document.page_content,
                        "fichier": document.metadata["source"],
                        "page": document.metadata["page"],
                        "type": document.metadata["type"],
                        "rang": rang,
                        "score_base": score,
                    }
                )
    for ligne in ecartes:
        ligne["score_positif"] = score_positif
    return score_positif, negatifs, ecartes


def completer_negatifs(
    exemples: list[dict],
    corpus: Corpus,
    base,
    sauvegarder: Callable[[], None],
    suivi: Callable[[str], None] = print,
    journal: Callable[[list[dict]], None] = lambda lignes: None,
) -> int:
    """Calcule les négatifs manquants, exemple par exemple, avec une sauvegarde chaque fois."""
    a_faire = [e for e in exemples if e["negatifs"] is None]
    for numero, exemple in enumerate(a_faire, start=1):
        classes = candidats(exemple["question"], corpus, base)
        score, negatifs, ecartes = filtrer_negatifs(
            exemple, classes, corpus.groupes, corpus.parties
        )
        exemple["positif"]["score_base"] = score
        exemple["negatifs"] = negatifs
        if ecartes:
            journal(ecartes)
        sauvegarder()
        suivi(f"Négatifs : {numero}/{len(a_faire)}")
    return len(a_faire)


def ajouter_ecartes(chemin: Path, lignes: list[dict]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as fichier:
        for ligne in lignes:
            fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
