"""Recherche dans les passages indexés, avec mots-clés et pages de suite."""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import snowballstemmer
from langchain_core.documents import Document

from maintidoc import config
from maintidoc.embeddings.text_encoder import embeddings
from maintidoc.retrieval.fusion import fusion_rrf
from maintidoc.retrieval.reranker import noter

# Avec RRF ou reranker : 20 pages candidates, comme pour l'évaluation du reranker.
NOMBRE_CANDIDATS = 20
LONGUEUR_RERANKER = 2000

MOTS_VIDES = set(
    "a au aux avec ce ces comment dans de des du elle en est et fait il ils je la le "
    "les leur lui ma mais me mes mon ne nous on ou par pas pour que quel quelle "
    "quelles quels qui sa se ses son sur ta te tes ton tu un une vos votre vous "
    "explique expliquer etape etapes cite citer page pages manuel manuels utilise utilisees "
    "imprimante imprimantes appareil appareils produit produits".split()
)


# Mots qui désignent une famille d'équipements (colonne famille du manifeste). Ces
# mots ne servent pas au classement BM25, mais ils limitent la recherche aux manuels
# de la famille. Les guides transverses (sécurité générale) en sont écartés : ils
# parlent aussi de « fonctionnement » et de « mise en marche ».
MOTS_FAMILLE = {
    "imprimante": {"imprimante", "imprimantes", "epson", "ecotank"},
    "pompe": {"pompe", "pompes", "wilo", "ksb"},
}


def sans_accents(texte: str) -> str:
    return "".join(
        lettre
        for lettre in unicodedata.normalize("NFD", texte.lower())
        if not unicodedata.combining(lettre)
    )


def familles_citees(question: str) -> set[str]:
    """Familles d'équipements nommées dans la question (imprimante, pompe…)."""
    termes = set(re.findall(r"[a-z0-9]+", sans_accents(question)))
    return {famille for famille, cles in MOTS_FAMILLE.items() if termes & cles}


@lru_cache(maxsize=4096)
def mots(texte):
    texte = sans_accents(texte)
    texte = re.sub(r"(?<=\w)-(?=\w)", "", texte)
    texte = re.sub(r"\b([a-z]+) (\d+)\b", r"\1\2", texte)
    termes = [
        mot
        for mot in re.findall(r"[a-z0-9]+", texte)
        if mot not in MOTS_VIDES and (len(mot) > 2 or any(c.isdigit() for c in mot))
    ]
    return snowballstemmer.stemmer("french").stemWords(termes)


def scores_bm25(
    requete: set[str], termes: list[Counter], titres: list[set[str]]
) -> list[float]:
    """BM25 : les mots rares, comme un code d'erreur, pèsent plus que « papier ».

    Un mot de la requête présent dans les premières lignes (le titre) ajoute un bonus.
    """
    frequences = Counter(mot for termes_doc in termes for mot in termes_doc)
    moyenne = sum(sum(termes_doc.values()) for termes_doc in termes) / len(termes) or 1
    scores = []
    for termes_doc, titre in zip(termes, titres):
        longueur = sum(termes_doc.values())
        score = sum(
            math.log(
                1 + (len(termes) - frequences[mot] + 0.5) / (frequences[mot] + 0.5)
            )
            * (
                (termes_doc[mot] * 2.5)
                / (termes_doc[mot] + 1.5 * (0.25 + 0.75 * longueur / moyenne))
                + (mot in titre)
            )
            for mot in requete
            if termes_doc[mot]
        )
        scores.append(score)
    return scores


def rechercher_passages(base, question, reformulation="", droits=None):
    """Passages pertinents ; droits limite la recherche aux droits_acces lisibles."""
    contenu = base.documents(droits=droits)
    pages_indexees = {}
    for document in contenu:
        texte, metadata = document.page_content, document.metadata
        cle = (metadata["source"], metadata["page"])
        if cle not in pages_indexees:
            pages_indexees[cle] = Document(page_content=texte, metadata=metadata)
        else:
            pages_indexees[cle].page_content += "\n" + texte
    # Un fragment de table des matières ne doit pas passer devant la procédure.
    documents = [
        doc
        for doc in pages_indexees.values()
        if not (
            re.search(r"\.{5,}", doc.page_content)
            and doc.page_content.count(".") / max(len(doc.page_content), 1) >= 0.08
        )
    ]
    if not documents:
        return []
    requete = set(mots(question + " " + reformulation))
    # Quand le modèle est nommé dans le fichier, rester dans son manuel.
    modeles = {
        mot for mot in mots(question) if re.fullmatch(r"[a-z]+\d+[a-z0-9]*", mot)
    }
    sources = {
        doc.metadata["source"]
        for doc in documents
        if modeles.intersection(mots(doc.metadata["source"]))
    }
    if sources:
        documents = [doc for doc in documents if doc.metadata["source"] in sources]
        # Le modèle sert à choisir le manuel, pas à privilégier sa page de couverture.
        requete.difference_update(mots(" ".join(sources)))
    elif familles := familles_citees(question):
        # Sans modèle nommé, une famille citée (« imprimante ») écarte les manuels des
        # autres familles, où « fonctionne » ou « marche » reviennent souvent.
        de_la_famille = [
            doc for doc in documents if doc.metadata.get("famille") in familles
        ]
        if de_la_famille:
            documents = de_la_famille
            sources = {doc.metadata["source"] for doc in documents}
    vecteur = embeddings().get_query_embedding(question)
    termes = [Counter(mots(doc.page_content)) for doc in documents]
    titres = [
        set(mots("\n".join(doc.page_content.splitlines()[:5]))) for doc in documents
    ]
    scores = scores_bm25(requete, termes, titres)
    ordre_lexical = [
        documents[i]
        for i in sorted(range(len(documents)), key=lambda i: -scores[i])
        if scores[i] > 0
    ]
    if config.RECHERCHE_RRF or config.RECHERCHE_RERANKER:
        semantiques = base.proches(
            vecteur, nombre=NOMBRE_CANDIDATS, sources=sources, droits=droits
        )
        ancres = ancres_classees(question, ordre_lexical, semantiques, pages_indexees)
    else:
        semantiques = base.proches(vecteur, sources=sources, droits=droits)
        ancres = ordre_lexical[:3] + semantiques

    # Conserver les étapes qui continuent sur les deux pages suivantes.
    resultat, pages = [], set()
    for ancre in ancres:
        source, page = ancre.metadata["source"], ancre.metadata["page"]
        # Une page commençant à l'étape 4 ne doit pas perdre les étapes précédentes.
        texte_page = pages_indexees[(source, page)].page_content
        lignes = [ligne.strip() for ligne in texte_page.splitlines() if ligne.strip()]
        if lignes and lignes[0] == str(page):
            lignes = lignes[1:]
        debut = page - 1 if lignes and re.match(r"^[2-9]\d*[.)]", lignes[0]) else page
        for numero in range(max(1, debut), debut + 3):
            if (source, numero) in pages:
                continue
            passages = [
                doc.page_content
                for doc in documents
                if doc.metadata["source"] == source and doc.metadata["page"] == numero
            ]
            if passages:
                pages.add((source, numero))
                resultat.append(
                    Document(
                        page_content="\n".join(passages)[:3000],
                        metadata={"source": source, "page": numero, "type": "texte"},
                    )
                )
            if len(resultat) == 6:
                return resultat
    return resultat


def assez_grande(figure) -> bool:
    """Écarte les petites icônes (moins de 40 points de côté)."""
    if "bbox" not in figure.metadata:
        return True
    x0, y0, x1, y1 = figure.metadata["bbox"]
    return min(x1 - x0, y1 - y0) >= 40


def figures_par_texte(figures, vecteur, sources, droits=None, nombre=2):
    """Figures proches d'un vecteur texte CLIP, limitées aux manuels donnés."""
    if not sources:
        return []
    candidates = figures.proches(
        vecteur, nombre=nombre * 3, sources=sources, droits=droits
    )
    return [figure for figure in candidates if assez_grande(figure)][:nombre]


def ancres_classees(question, lexicaux, semantiques, pages_indexees):
    """Pages d'ancrage : fusion RRF des deux classements, puis reranker, selon réglages."""

    def cle(document):
        return (document.metadata["source"], document.metadata["page"])

    pages_lexicales = list(dict.fromkeys(cle(d) for d in lexicaux))
    pages_semantiques = list(dict.fromkeys(cle(d) for d in semantiques))
    if config.RECHERCHE_RRF:
        noms = {f"{s}|{p}": (s, p) for s, p in pages_lexicales + pages_semantiques}
        ordre = [
            noms[nom]
            for nom in fusion_rrf(
                [
                    [f"{s}|{p}" for s, p in pages_lexicales[:NOMBRE_CANDIDATS]],
                    [f"{s}|{p}" for s, p in pages_semantiques],
                ]
            )
        ]
    else:
        ordre = list(dict.fromkeys(pages_lexicales[:3] + pages_semantiques))
    candidats = [pages_indexees[page] for page in ordre[:NOMBRE_CANDIDATS]]
    if config.RECHERCHE_RERANKER and candidats:
        notes = noter(question, [c.page_content[:LONGUEUR_RERANKER] for c in candidats])
        # Tri stable : à note égale, l'ordre précédent est conservé.
        candidats = [c for _, c in sorted(zip(notes, candidats), key=lambda n: -n[0])]
    return candidats


def figures_des_pages(figures, documents):
    resultat = []
    for doc in documents:
        contenu = figures.documents(
            criteres={"source": doc.metadata["source"], "page": doc.metadata["page"]}
        )
        # Écarter les petites icônes et préférer la figure principale de la page.
        contenu = [figure for figure in contenu if assez_grande(figure)]
        if contenu:
            resultat.append(
                max(
                    contenu,
                    key=lambda figure: (
                        (
                            (figure.metadata["bbox"][2] - figure.metadata["bbox"][0])
                            * (figure.metadata["bbox"][3] - figure.metadata["bbox"][1])
                        )
                        if "bbox" in figure.metadata
                        else 0
                    ),
                )
            )
        if len(resultat) == 2:
            break
    return resultat
