"""Enregistrer les fichiers importés et retrouver les photos fournies."""

import hashlib
import re
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from maintidoc import config

TAILLE_MAX = 50 * 1024 * 1024
EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


def enregistrer_fichier(nom, contenu):
    # Le nom reçu du navigateur ne doit jamais choisir un chemin sur le disque.
    nom = nom.replace("\\", "/").rsplit("/", 1)[-1]
    extension = Path(nom).suffix.lower()
    if not contenu or len(contenu) > TAILLE_MAX:
        raise ValueError(
            "Le fichier doit contenir des données et ne pas dépasser 50 Mo."
        )
    try:
        if extension == ".pdf":
            with pymupdf.open(stream=contenu, filetype="pdf") as pdf:
                if pdf.needs_pass or not len(pdf):
                    raise ValueError("PDF protégé ou sans page.")
            dossier = "documents"
        elif extension in EXTENSIONS_IMAGES:
            with Image.open(BytesIO(contenu)) as image:
                attendu = {
                    ".png": "PNG",
                    ".jpg": "JPEG",
                    ".jpeg": "JPEG",
                    ".webp": "WEBP",
                }
                if image.format != attendu[extension]:
                    raise ValueError(
                        "Le contenu ne correspond pas à l'extension de l'image."
                    )
                image.verify()
            dossier = "images"
        else:
            raise ValueError("Formats acceptés : PDF, PNG, JPEG et WebP.")
    except Exception as erreur:
        raise ValueError(f"Fichier invalide : {erreur}") from erreur
    radical = re.sub(r"[^\w-]", "_", Path(nom).stem)[:80] or "document"
    empreinte = hashlib.sha256(contenu).hexdigest()[:12]
    chemin = config.dossier(dossier) / f"{radical}_{empreinte}{extension}"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    # Le contenu détermine le nom : deux documents différents ne s'écrasent pas.
    try:
        with chemin.open("xb") as fichier:
            fichier.write(contenu)
    except FileExistsError:
        if chemin.read_bytes() != contenu:
            raise ValueError("Un fichier différent porte déjà ce nom.") from None
    return chemin


def trouver_photo(reference: str) -> Path:
    """Une référence désigne uniquement un fichier du dossier data/images."""
    for photo in sorted(config.dossier("images").glob("*")):
        if photo.suffix.lower() in EXTENSIONS_IMAGES:
            if reference in {photo.name, photo.stem}:
                return photo
    raise FileNotFoundError(f"Photo '{reference}' absente de data/images.")
