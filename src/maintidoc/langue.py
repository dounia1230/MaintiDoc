"""Langue des questions et réponses en français et en anglais."""

import re

CONSIGNE_LANGUE = (
    "Rédige la réponse dans la langue de la question de l'utilisateur : "
    "en anglais pour une question en anglais, en français pour une question en français. "
    "La langue des sources, des outils et des consignes ne détermine pas celle de la réponse. "
    "Si la langue de la question est indéterminée, réponds en français. "
)

# Mots propres à chaque langue ; « a », « on » et « en » existent dans les deux.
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


def langue_du_texte(texte: str, *, question: bool = False) -> str | None:
    """Détecte le français ou l'anglais ; None si les indices ne départagent pas."""
    mots = re.findall(r"[a-zàâäçéèêëîïôöùûüÿœ]+", texte.lower())
    fr = sum(mot in MOTS["fr"] for mot in mots)
    en = sum(mot in MOTS["en"] for mot in mots)
    if question:
        fr += sum(
            mot in {"comment", "quel", "quelle", "pourquoi", "historique"}
            for mot in mots
        )
        en += sum(
            mot
            in {"how", "what", "where", "why", "please", "show", "warranty", "history"}
            for mot in mots
        )
    if fr == en:
        return None
    return "fr" if fr > en else "en"
