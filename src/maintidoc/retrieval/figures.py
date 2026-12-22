"""Retrouver uniquement les figures locales citées dans une réponse."""

import re

import pymupdf
from PIL import Image

from maintidoc import config

PIED_SOURCES = "\n\nSources consultées :\n"
LIGNE_SOURCE = r"^- (.+), page (\d+)(?:, figure : (.+))?$"


def sources_reponse(reponse: str) -> list[dict]:
    """Sources listées dans le pied ajouté par MCP, sans doublon et dans l'ordre."""
    _, separateur, references = reponse.rpartition(PIED_SOURCES)
    if not separateur:
        return []
    lignes = dict.fromkeys(re.findall(LIGNE_SOURCE, references, flags=re.MULTILINE))
    return [
        {"source": source, "page": int(page), "figure": figure.strip() or None}
        for source, page, figure in lignes
    ]


def reserves_reponse(reponse: str) -> dict:
    """Incertitude et clarification placées par MCP avant le pied des sources."""
    texte = reponse.rpartition(PIED_SOURCES)[0] or reponse
    reserves = {"incertitude": None, "clarification": None}
    for cle, etiquette in (
        ("incertitude", "Incertitude"),
        ("clarification", "Clarification"),
    ):
        trouve = re.search(rf"\n\n{etiquette} : (.+)$", texte, flags=re.MULTILINE)
        if trouve:
            reserves[cle] = trouve[1].strip()
    return reserves


def sans_tiret_de_modele(texte: str) -> str:
    """Minuscules, « ET-2830 » ou « ET 2830 » écrits « et2830 » (et « page136 »)."""
    return re.sub(r"(?<=[a-z])[-_ ](?=\d)", "", texte.lower())


def cite_par_modele(source: str, page: str, texte: str) -> bool:
    """La réponse cite la page avec le modèle tiré du fichier (« ET-2830, page 136 »)."""
    normalise = sans_tiret_de_modele(texte)
    modeles = re.findall(r"[a-z]+\d+[a-z0-9]*", sans_tiret_de_modele(source))
    return any(
        re.search(rf"\b{modele}\b[^\n\]]{{0,40}}?\bpages?\s*{page}\b", normalise)
        for modele in modeles
    )


def figures_reponse(reponse):
    # Ce pied de réponse est ajouté par MCP, après la génération du texte.
    texte, separateur, references = reponse.rpartition(PIED_SOURCES)
    if not separateur:
        return []
    pages = list(
        dict.fromkeys(
            re.findall(
                r"^- (.+), page (\d+)(?:, figure : .+)?$",
                references,
                flags=re.MULTILINE,
            )
        )
    )
    # Une page consultée ne constitue pas forcément une source de la réponse finale.
    source_unique = len({source for source, _ in pages}) == 1
    citees = [
        (source, page)
        for source, page in pages
        if re.search(re.escape(source) + r"[`*\s]*,\s*page\s+" + page + r"\b", texte)
        or cite_par_modele(source, page, texte)
        or (
            source_unique
            and re.search(r"\bpages?\s+" + page + r"\b", texte, flags=re.IGNORECASE)
        )
    ]
    retenues = set(citees or pages)
    dossier = config.dossier("figures").resolve()
    figures, deja_vues = [], set()
    for source, page, reference in re.findall(
        r"^- (.+), page (\d+), figure : (.+)$", references, flags=re.MULTILINE
    ):
        if (source, page) not in retenues:
            continue
        chemin = (config.DATA / reference.strip()).resolve()
        if (
            not chemin.is_relative_to(dossier)
            or not chemin.is_file()
            or chemin.suffix.lower() != ".png"
            or chemin in deja_vues
        ):
            continue
        try:
            with Image.open(chemin) as image:
                if min(image.size) < 80:
                    continue
                image.verify()
        except (OSError, ValueError):
            continue
        deja_vues.add(chemin)
        figures.append(
            {
                # Garder les pixels dans l'historique, même après une réindexation.
                "contenu": chemin.read_bytes(),
                "legende": f"{source}, page {page} — figure : {reference}",
                # Illustration d'une page citée dans le texte, et non d'une page
                # seulement consultée : les bots n'envoient que celles-ci.
                "citee": (source, page) in citees,
            }
        )
        if len(figures) == 2:
            break
    if figures:
        return figures

    # Les dessins vectoriels ne sont pas des images intégrées : montrer la page.
    dossier_manuels = config.dossier("documents").resolve()
    for source, page in citees or pages:
        chemin = (dossier_manuels / source).resolve()
        cle = (chemin, int(page))
        if (
            not chemin.is_relative_to(dossier_manuels)
            or chemin.suffix.lower() != ".pdf"
            or cle in deja_vues
        ):
            continue
        try:
            with pymupdf.open(chemin) as pdf:
                if not 1 <= int(page) <= len(pdf):
                    continue
                pixels = pdf[int(page) - 1].get_pixmap(dpi=100, alpha=False)
                contenu = pixels.tobytes("png")
        except (OSError, RuntimeError, ValueError):
            continue  # Une source indisponible n'empêche pas de lire la réponse.
        deja_vues.add(cle)
        figures.append(
            {
                "contenu": contenu,
                "legende": f"{source}, page {page} — aperçu du manuel",
                # Une page entière n'est pas une illustration.
                "citee": False,
            }
        )
        if len(figures) == 2:
            break
    return figures
