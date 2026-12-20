"""Reconstitue le corpus de data/documents à partir du manifeste versionné.

1. Télécharge les documents publics listés dans data/documents/manifest.csv
   (colonne url_source) qui manquent dans data/documents/.
2. Régénère les fiches internes fictives depuis data/fiches_internes/*.md.

Les PDF ne sont jamais commités. Un document dont l'adresse demande une connexion,
un formulaire ou un CAPTCHA renvoie une page HTML : il est refusé et signalé.

Usage : uv run python scripts/telecharger_corpus.py [--forcer] [--sans-fiches]
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from maintidoc.ingestion.corpus import generer_fiches, telecharger_corpus

FICHES = Path(__file__).resolve().parents[1] / "data" / "fiches_internes"


def main(argv: list[str] | None = None) -> int:
    analyse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analyse.add_argument(
        "--forcer", action="store_true", help="retélécharge les PDF déjà présents"
    )
    analyse.add_argument(
        "--sans-fiches", action="store_true", help="ne régénère pas les fiches fictives"
    )
    options = analyse.parse_args(argv)
    bilan = telecharger_corpus(forcer=options.forcer)
    print(
        f"{len(bilan['telecharges'])} téléchargé(s), {len(bilan['presents'])} déjà "
        f"présent(s), {len(bilan['ignores'])} sans adresse publique."
    )
    for doc_id, erreur in bilan["erreurs"].items():
        print(f"Erreur — {doc_id} : {erreur}")
    if not options.sans_fiches:
        fiches = generer_fiches(FICHES, date=date.today().isoformat())
        print(f"{len(fiches)} fiche(s) interne(s) fictive(s) générée(s).")
    return 1 if bilan["erreurs"] else 0


if __name__ == "__main__":
    sys.exit(main())
