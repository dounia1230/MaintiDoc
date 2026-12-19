"""Le README montre le graphe LangGraph tel que le code le construit (livrable L3.1)."""

from pathlib import Path

import pytest

from maintidoc.agents import graph

RACINE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fichier", ["README.md", "docs/workflow_langgraph.md"])
def test_la_documentation_montre_le_graphe_actuel(fichier):
    # Construire le graphe n'appelle aucun modèle : seuls les nœuds sont déclarés.
    mermaid = graph.construire_graphe().get_graph().draw_mermaid()
    assert mermaid.strip() in (RACINE / fichier).read_text(encoding="utf-8")
