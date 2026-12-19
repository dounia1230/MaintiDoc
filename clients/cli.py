"""Point d'entrée : une question en argument, ou une boucle interactive."""

import argparse
import asyncio

from maintidoc.agents.graph import interroger
from maintidoc.ingestion.uploads import trouver_photo
from maintidoc.security import comptes

COMPTE_PAR_DEFAUT = "tech.casa"


async def poser_question(question, photo_reference="", compte=COMPTE_PAR_DEFAUT):
    # Le compte fixe les documents lisibles ; ses droits sont relus côté serveur.
    utilisateur = comptes.compte(compte)
    if utilisateur is None:
        raise SystemExit(
            f"Compte inconnu : {compte}. Lancez uv run maintidoc-comptes init."
        )
    if photo_reference:
        # Signaler une référence invalide avant d'appeler le LLM.
        trouver_photo(photo_reference)
    resultat = await interroger(
        question,
        photo_reference,
        suivi=lambda etape: print(f"  -> {etape}", flush=True),
        utilisateur=utilisateur,
    )
    print(f"\n{resultat['reponse']}\n")


async def main():
    parser = argparse.ArgumentParser(
        description="Service après-vente : documentation ou garantie"
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument(
        "--photo", default="", help="Référence d'une photo dans data/images"
    )
    parser.add_argument(
        "--compte",
        default=COMPTE_PAR_DEFAUT,
        help=f"Compte de démonstration utilisé (par défaut {COMPTE_PAR_DEFAUT})",
    )
    args = parser.parse_args()
    if args.question:
        await poser_question(args.question, args.photo, args.compte)
        return
    print("SAV — tape exit pour quitter. Chaque question est indépendante.")
    while True:
        question = input("Question : ").strip()
        if question.lower() == "exit":
            break
        if question:
            photo = input("Référence photo (Entrée si aucune) : ").strip()
            await poser_question(question, photo, args.compte)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        pass
