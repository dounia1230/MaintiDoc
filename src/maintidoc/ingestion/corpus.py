"""Corpus documentaire : manifeste, fiches internes fictives et téléchargement.

Le manifeste data/documents/manifest.csv est versionné, pas les PDF. On les retrouve :
- en téléchargeant les documents publics du manifeste (scripts/telecharger_corpus.py) ;
- en générant les fiches internes fictives depuis data/fiches_internes/*.md
  (scripts/generer_fiches_internes.py).
"""

import csv
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pymupdf
import yaml

from maintidoc import config
from maintidoc.ingestion.manifeste import COLONNES, chemin_manifeste, lire_manifeste
from maintidoc.security.roles import ROLES

MENTION_FICTIVE = "Document fictif – projet pédagogique"
TAILLE_MAX = 80 * 1024 * 1024
DELAI = 120
# Client générique : aucune donnée personnelle dans les requêtes.
ENTETES = {"User-Agent": "maintidoc-corpus/1.0"}


def ecrire_manifeste(lignes: list[dict], chemin: Path | None = None) -> None:
    chemin = chemin or chemin_manifeste()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8", newline="") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=COLONNES, lineterminator="\n")
        ecrivain.writeheader()
        for ligne in lignes:
            ecrivain.writerow({colonne: ligne.get(colonne, "") for colonne in COLONNES})


def mettre_a_jour_manifeste(nouvelles: list[dict]) -> None:
    """Remplace les lignes de même doc_id, ajoute les autres à la fin."""
    lignes = lire_manifeste()
    for ligne in nouvelles:
        lignes[ligne["doc_id"]] = ligne
    ecrire_manifeste(list(lignes.values()))


# --- Fiches internes fictives -------------------------------------------------


def lire_fiche(chemin: Path) -> tuple[dict, str]:
    """En-tête YAML (entre deux lignes ---) et corps Markdown simple."""
    texte = chemin.read_text(encoding="utf-8")
    morceaux = texte.split("---", 2)
    if len(morceaux) != 3 or morceaux[0].strip():
        raise ValueError(f"{chemin.name} : en-tête YAML manquant.")
    entete = yaml.safe_load(morceaux[1]) or {}
    if entete.get("droits_acces") not in ROLES:
        raise ValueError(f"{chemin.name} : droits_acces invalide.")
    return entete, morceaux[2].strip()


STYLES = {
    # style : (police, taille, espace avant, retrait)
    "mention": ("hebo", 10, 0, 0),
    "h1": ("hebo", 16, 10, 0),
    "h2": ("hebo", 13, 12, 0),
    "p": ("helv", 11, 6, 0),
    "li": ("helv", 11, 3, 14),
}


def blocs_fiche(corps: str) -> list[tuple[str, str]]:
    """Markdown limité aux titres, listes et paragraphes : (style, texte)."""
    blocs = []
    for ligne in corps.splitlines():
        ligne = ligne.strip().replace("**", "")
        if not ligne:
            continue
        if ligne.startswith("## "):
            blocs.append(("h2", ligne[3:]))
        elif ligne.startswith("# "):
            blocs.append(("h1", ligne[2:]))
        elif ligne.startswith("- "):
            blocs.append(("li", "• " + ligne[2:]))
        elif re.match(r"^\d+\.\s", ligne):
            blocs.append(("li", ligne))
        else:
            blocs.append(("p", ligne))
    return blocs


def rendre_pdf(corps: str, sortie: Path) -> None:
    """PDF A4 ; la mention fictive ouvre le texte et figure en pied de chaque page.

    TextWriter place les glyphes sans ligatures : « fictif » reste cherchable.
    """
    format_ = pymupdf.paper_rect("a4")
    haut, bas, marge = 60, format_.height - 60, 50
    polices = {nom: pymupdf.Font(nom) for nom in ("helv", "hebo")}
    pdf = pymupdf.open()
    page, y = None, bas
    for style, texte in [("mention", MENTION_FICTIVE), *blocs_fiche(corps)]:
        police, taille, avant, retrait = STYLES[style]
        y += avant
        while texte:
            if page is None or y + taille * 1.5 > bas:
                page, y = pdf.new_page(width=format_.width, height=format_.height), haut
                pied = pymupdf.TextWriter(page.rect)
                pied.append((marge, bas + 30), MENTION_FICTIVE, polices["helv"], 8)
                pied.write_text(page)
            ecrivain = pymupdf.TextWriter(page.rect)
            restes = ecrivain.fill_textbox(
                pymupdf.Rect(marge + retrait, y, format_.width - marge, bas),
                texte,
                font=polices[police],
                fontsize=taille,
            )
            ecrivain.write_text(page)
            y = ecrivain.last_point.y + taille * 0.4
            texte = " ".join(reste[0] for reste in restes)
            if texte:
                y = bas
    pdf.save(sortie)
    pdf.close()


def generer_fiches(sources: Path, date: str) -> list[Path]:
    """Rend chaque fiche en PDF dans data/documents et met le manifeste à jour."""
    dossier = config.dossier("documents")
    dossier.mkdir(parents=True, exist_ok=True)
    chemins, lignes = [], []
    for source in sorted(sources.glob("*.md")):
        entete, corps = lire_fiche(source)
        sortie = dossier / f"{source.stem}.pdf"
        rendre_pdf(corps, sortie)
        chemins.append(sortie)
        lignes.append(
            {
                "doc_id": source.stem,
                "titre": entete["titre"],
                "fabricant": "MAINTiDOC (fictif)",
                "modele": entete.get("modele", ""),
                "famille": entete["famille"],
                "equipment_id": entete.get("equipment_id", ""),
                "langue": "fr",
                "version": str(entete.get("version", "")),
                "droits_acces": entete["droits_acces"],
                "url_source": "",
                "date_telechargement": date,
                "licence": MENTION_FICTIVE,
            }
        )
    mettre_a_jour_manifeste(lignes)
    return chemins


# --- Téléchargement -----------------------------------------------------------


def _verifier_pdf(contenu: bytes) -> None:
    if not contenu.startswith(b"%PDF"):
        raise ValueError("la réponse n'est pas un PDF (page de connexion ou erreur ?)")
    with pymupdf.open(stream=contenu, filetype="pdf") as pdf:
        if not len(pdf):
            raise ValueError("PDF sans page")


def telecharger(url: str, client: httpx.Client) -> bytes:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"adresse refusée : {url}")
    reponse = client.get(url, headers=ENTETES, follow_redirects=True, timeout=DELAI)
    reponse.raise_for_status()
    contenu = reponse.content
    if len(contenu) > TAILLE_MAX:
        raise ValueError("fichier trop volumineux")
    _verifier_pdf(contenu)
    return contenu


def telecharger_corpus(
    client: httpx.Client | None = None, forcer: bool = False
) -> dict:
    """Télécharge les documents publics du manifeste absents de data/documents."""
    dossier = config.dossier("documents")
    dossier.mkdir(parents=True, exist_ok=True)
    bilan = {"telecharges": [], "presents": [], "ignores": [], "erreurs": {}}
    client = client or httpx.Client()
    for doc_id, ligne in lire_manifeste().items():
        url, cible = ligne["url_source"], dossier / f"{doc_id}.pdf"
        if not url or url == "inconnue":
            bilan["ignores"].append(doc_id)
            continue
        if cible.exists() and not forcer:
            bilan["presents"].append(doc_id)
            continue
        try:
            contenu = telecharger(url, client)
        except (httpx.HTTPError, ValueError, RuntimeError) as erreur:
            bilan["erreurs"][doc_id] = str(erreur) or type(erreur).__name__
            continue
        temporaire = cible.with_suffix(".pdf.tmp")
        temporaire.write_bytes(contenu)
        temporaire.replace(cible)
        bilan["telecharges"].append(doc_id)
    return bilan
