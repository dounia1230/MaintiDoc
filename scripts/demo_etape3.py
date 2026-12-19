"""Démonstration de bout en bout de l'étape 3 (livrable L3.6).

Consulter l'historique, proposer un ticket, vérifier qu'aucun ticket n'existe avant
l'approbation, approuver, rejouer l'approbation (même ticket), annuler un second
brouillon, puis montrer un refus d'accès à un autre site.

Tout passe par la vraie API (clés de compte réelles), le vrai serveur MCP de
maintenance et le vrai graphe LangGraph. Les données sont copiées dans un dossier
temporaire : ni data/ ni .env ne sont modifiés.

    uv run python scripts/demo_etape3.py                  # modèle d'analyse réel (Ollama)
    uv run python scripts/demo_etape3.py --modele-simule  # sans Ollama, réponses fixes
    uv run python scripts/demo_etape3.py --sortie demo.md # journal Markdown dans un fichier
"""

import argparse
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from maintidoc import config
from maintidoc.agents import maintenance
from maintidoc.agents.maintenance import AnalyseMaintenance
from maintidoc.api import main as api_main
from maintidoc.mcp import client
from maintidoc.mcp.maintenance_serveur import serveur_en_fil
from maintidoc.security import comptes

GRAINE = Path(__file__).resolve().parents[1] / "data" / "maintenance" / "parc_demo.json"
PROBLEME = "IMP-CASA-01 fait des bourrages papier depuis ce matin"
AUTRE_PROBLEME = "IMP-CASA-01 laisse des traces d'encre sur les pages"


class AnalyseSimulee:
    """Analyse fixe à la place d'Ollama : un ticket est toujours jugé nécessaire."""

    def with_structured_output(self, *args, **kwargs):
        return self

    async def ainvoke(self, messages):
        question = (
            messages[-1][1].split("\n", 1)[0].removeprefix("Question du technicien : ")
        )
        return AnalyseMaintenance(
            synthese="Analyse simulée : la demande signale un problème à traiter.",
            ticket_necessaire=True,
            titre=question[:120],
            description=f"Signalement : {question}. Historique consulté avant envoi.",
        )


class Demo:
    def __init__(self, api: TestClient, cles: dict[str, str]):
        self.api = api
        self.cles = cles
        self.journal: list[str] = []

    def noter(self, *lignes: str):
        self.journal.extend(lignes)

    def entetes(self, compte: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.cles[compte]}"}

    def tickets(self, compte: str, equipement: str) -> list[str]:
        r = self.api.get(
            f"/equipements/{equipement}/tickets", headers=self.entetes(compte)
        )
        return [ticket["id"] for ticket in r.json()["tickets"]]

    def question(self, compte: str, texte: str) -> dict:
        r = self.api.post(
            "/questions", json={"question": texte}, headers=self.entetes(compte)
        )
        corps = r.json()
        self.noter(
            f"- Question de `{compte}` : « {texte} » → HTTP {r.status_code}, "
            f"statut `{corps.get('statut')}`"
        )
        if corps.get("brouillon"):
            b = corps["brouillon"]
            self.noter(f"  - Brouillon proposé : « {b['titre']} »")
        return corps

    def decider(self, compte: str, corps: dict, decision: str) -> dict:
        r = self.api.post(
            f"/conversations/{corps['conversation_id']}/approbation",
            json={"decision": decision, "empreinte": corps["brouillon"]["empreinte"]},
            headers=self.entetes(compte),
        )
        resultat = r.json()
        self.noter(
            f"  - `{decision}` → HTTP {r.status_code} : "
            f"{resultat.get('reponse') or resultat.get('detail')}"
        )
        return resultat


def executer(modele_simule: bool = False) -> list[str]:
    """Déroule le scénario et renvoie le journal Markdown, ligne par ligne."""
    os.environ.setdefault("MAINTIDOC_SECRET", secrets.token_urlsafe(32))
    donnees_reelles = config.DATA
    url_reelle = client.MAINTENANCE_MCP_URL
    modele_reel = maintenance.modele
    dossier = Path(tempfile.mkdtemp(prefix="maintidoc_demo_"))
    try:
        config.DATA = dossier
        (dossier / "maintenance").mkdir()
        shutil.copy(GRAINE, dossier / "maintenance" / "parc_demo.json")
        cles = comptes.creer_comptes_demo()
        if modele_simule:
            maintenance.modele = AnalyseSimulee
        with (
            serveur_en_fil() as url,
            TestClient(api_main.app, base_url=config.API_URL) as api,
        ):
            client.MAINTENANCE_MCP_URL = url
            return _scenario(Demo(api, cles), modele_simule)
    finally:
        config.DATA = donnees_reelles
        client.MAINTENANCE_MCP_URL = url_reelle
        maintenance.modele = modele_reel
        shutil.rmtree(dossier, ignore_errors=True)


def _scenario(demo: Demo, modele_simule: bool) -> list[str]:
    demo.noter(
        "# Démonstration de l'étape 3",
        "",
        f"Modèle d'analyse : {'simulé' if modele_simule else 'Ollama (réel)'}.",
        "",
        "## 1. Consulter l'historique",
    )
    r = demo.api.get(
        "/equipements/IMP-CASA-01/historique", headers=demo.entetes("tech.casa")
    )
    historique = r.json()
    demo.noter(
        f"- `GET /equipements/IMP-CASA-01/historique` → HTTP {r.status_code}, "
        f"{len(historique['interventions'])} interventions ; tickets ouverts : "
        f"{demo.tickets('tech.casa', 'IMP-CASA-01') or 'aucun'}"
    )

    demo.noter("", "## 2. Proposer un ticket")
    corps = demo.question("tech.casa", PROBLEME)
    if not corps.get("brouillon"):
        demo.noter("- Aucun brouillon proposé par le modèle : reformulez la demande.")
        return demo.journal
    avant = demo.tickets("tech.casa", "IMP-CASA-01")
    demo.noter(
        f"- Tickets ouverts avant l'approbation : {avant or 'aucun'} "
        "(rien n'est créé tant que le technicien n'a pas approuvé)"
    )

    demo.noter("", "## 3. Approbation explicite, puis second clic")
    premier = demo.decider("tech.casa", corps, "approuver")
    second = demo.decider("tech.casa", corps, "approuver")
    apres = demo.tickets("tech.casa", "IMP-CASA-01")
    demo.noter(
        f"- Tickets ouverts après : {apres} ; même ticket au second clic : "
        f"{premier.get('ticket') == second.get('ticket')}"
    )

    demo.noter("", "## 4. Annulation d'un autre brouillon")
    corps = demo.question("tech.casa", AUTRE_PROBLEME)
    if corps.get("brouillon"):
        demo.decider("tech.casa", corps, "annuler")
        demo.noter(
            f"- Tickets ouverts après l'annulation : "
            f"{demo.tickets('tech.casa', 'IMP-CASA-01')}"
        )

    demo.noter("", "## 5. Contrôles d'accès")
    r = demo.api.get(
        "/equipements/IMP-RABAT-01/historique", headers=demo.entetes("tech.casa")
    )
    demo.noter(
        f"- `tech.casa` sur IMP-RABAT-01 → HTTP {r.status_code} : {r.json()['detail']}"
    )
    r = demo.api.post("/index", headers=demo.entetes("tech.casa"))
    demo.noter(
        f"- `tech.casa` lance l'indexation → HTTP {r.status_code} : {r.json()['detail']}"
    )
    return demo.journal


def main(argv: list[str] | None = None) -> None:
    analyse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analyse.add_argument(
        "--modele-simule", action="store_true", help="analyse fixe à la place d'Ollama"
    )
    analyse.add_argument("--sortie", type=Path, help="fichier Markdown du journal")
    options = analyse.parse_args(argv)
    texte = "\n".join(executer(options.modele_simule)) + "\n"
    if options.sortie:
        options.sortie.write_text(texte, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(texte)


if __name__ == "__main__":
    main()
