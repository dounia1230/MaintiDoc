"""Le README montre le graphe LangGraph tel que le code le construit (livrable L3.1)."""

from pathlib import Path

from maintidoc.agents import graph

RACINE = Path(__file__).resolve().parents[1]


def test_readme_montre_le_graphe_actuel():
    # Construire le graphe n'appelle aucun modèle : seuls les nœuds sont déclarés.
    mermaid = graph.construire_graphe().get_graph().draw_mermaid()
    assert mermaid.strip() in (RACINE / "README.md").read_text(encoding="utf-8")
