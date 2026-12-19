"""Extraction des images intégrées et des schémas vectoriels d'une page PDF."""

from pathlib import Path

import pymupdf
from llama_index.core.schema import ImageDocument

from maintidoc import config


def extraire_figures(
    page: pymupdf.Page,
    metadata: dict,
    dossier: Path,
    zones_tableaux: list[pymupdf.Rect],
) -> list[ImageDocument]:
    numero = metadata["page"]
    figures = []
    zones_images = []
    for index, bloc in enumerate(page.get_text("dict")["blocks"], start=1):
        if bloc["type"] != 1 or not bloc["image"]:
            continue
        zones_images.append(pymupdf.Rect(bloc["bbox"]))
        chemin = dossier / f"page_{numero}_figure_{index}.png"
        pixels = pymupdf.Pixmap(bloc["image"])
        if pixels.colorspace is None or pixels.colorspace.n > 3:
            pixels = pymupdf.Pixmap(pymupdf.csRGB, pixels)
        pixels.save(chemin)
        figures.append(
            ImageDocument(
                image_path=str(chemin),
                metadata={
                    **metadata,
                    "type": "figure",
                    "image": str(chemin.relative_to(config.DATA)),
                    "origine": "image_integree",
                    "bbox": list(bloc["bbox"]),
                },
            )
        )
    # Les schémas vectoriels n'apparaissent pas dans les blocs image du PDF.
    dessins = [
        d for d in page.get_drawings() if max(d["rect"].width, d["rect"].height) >= 12
    ]
    # Les pages très complexes deviennent un aperçu unique, sans regroupement coûteux.
    if len(dessins) > 200:
        ensemble = pymupdf.Rect()
        for dessin in dessins:
            ensemble |= dessin["rect"]
        zones = [ensemble]
    else:
        zones = page.cluster_drawings(drawings=dessins)
    for index, zone in enumerate(zones, start=1):
        zone = pymupdf.Rect(zone)
        if zone.width < 60 or zone.height < 60:
            continue
        if any(
            (zone & autre).get_area() / min(zone.get_area(), autre.get_area()) > 0.8
            for autre in zones_tableaux + zones_images
            if autre.get_area() > 0
        ):
            continue
        clip = (
            pymupdf.Rect(zone.x0 - 6, zone.y0 - 6, zone.x1 + 6, zone.y1 + 6) & page.rect
        )
        if clip.is_empty:
            continue
        chemin = dossier / f"page_{numero}_dessin_{index}.png"
        page.get_pixmap(clip=clip, dpi=120, alpha=False).save(chemin)
        figures.append(
            ImageDocument(
                image_path=str(chemin),
                metadata={
                    **metadata,
                    "type": "figure",
                    "image": str(chemin.relative_to(config.DATA)),
                    "origine": "dessin_vectoriel",
                    "bbox": list(zone),
                },
            )
        )
    return figures
