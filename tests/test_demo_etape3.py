"""Le script de démonstration L3.6 se déroule de bout en bout avec un modèle simulé."""

import importlib.util
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from maintidoc import config
from maintidoc.agents import graph

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_etape3.py"


def charger_script():
    spec = importlib.util.spec_from_file_location("demo_etape3", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_ticket_cree_seulement_apres_approbation(monkeypatch, secret):
    monkeypatch.setattr(graph, "MEMOIRE", InMemorySaver())
    donnees = config.DATA
    journal = "\n".join(charger_script().executer(modele_simule=True))
    assert config.DATA == donnees  # les données réelles ne sont pas touchées
    avant = journal.index("Tickets ouverts avant l'approbation : aucun")
    creation = journal.index("Ticket T-0004 créé pour IMP-CASA-01")
    assert avant < creation
    assert "même ticket au second clic : True" in journal
    assert "Brouillon annulé : aucun ticket créé." in journal
    assert "Tickets ouverts après l'annulation : ['T-0004']" in journal
    assert "HTTP 403 : Accès refusé : IMP-RABAT-01" in journal
    assert "HTTP 403 : Action réservée aux chefs d'équipe" in journal
