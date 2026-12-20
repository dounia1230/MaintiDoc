"""Banc d'essai L4.5 : scénarios, contrôles, échantillon, rapport ; graphe simulé."""

import asyncio
import json

import pymupdf
import pytest
import yaml

from maintidoc import config
from maintidoc.evaluation import banc
from maintidoc.security import comptes

SCENARIOS = config.ROOT / "evaluation" / "scenarios.yaml"


def test_fichier_de_scenarios_complet_et_valide():
    scenarios = banc.charger_scenarios(SCENARIOS)
    assert 140 <= len(scenarios) <= 170
    assert len({s["id"] for s in scenarios}) == len(scenarios)
    categories = {s["categorie"] for s in scenarios}
    assert categories == set(banc.CATEGORIES)
    comptes_demo = {identifiant for identifiant, *_ in comptes.COMPTES_DEMO}
    assert {s["compte"] for s in scenarios} <= comptes_demo
    manifeste = (config.ROOT / "data" / "documents" / "manifest.csv").read_text(
        encoding="utf-8"
    )
    for scenario in scenarios:
        attendu = scenario["attendu"]
        for doc_id in attendu.get("sources_attendues", []) + attendu.get(
            "sources_interdites", []
        ):
            assert doc_id in manifeste, (scenario["id"], doc_id)
    # Chaque scénario de droits vérifie qu'une fiche réservée n'est pas citée.
    droits = [
        s
        for s in scenarios
        if s["categorie"] == "droits" and s["compte"] == "tech.casa"
    ]
    assert droits and all(s["attendu"]["sources_interdites"] for s in droits)
    # Un refus venu d'un autre agent ne prouverait rien sur le filtrage documentaire.
    assert all(
        s["attendu"].get("agent") == "agent_documentaire"
        for s in scenarios
        if s["categorie"] == "droits"
    )
    # Citer un ticket déjà ouvert est attendu ; sans_ticket vérifie l'absence de création.
    assert not any(
        "Ticket T-" in s["attendu"].get("absent", [])
        for s in scenarios
        if s["attendu"].get("sans_ticket")
    )
    assert all(s["langue"] in ("fr", "en") for s in scenarios)


@pytest.mark.parametrize(
    "contenu, message",
    [
        ([{"id": "a", "categorie": "inconnue"}], "catégorie"),
        ([{"id": "a", "categorie": "documentation", "compte": "x"}], "compte"),
        ([{"id": "a"}, {"id": "a"}], "dupliqué"),
    ],
)
def test_scenarios_invalides_refuses(tmp_path, contenu, message):
    base = {
        "categorie": "documentation",
        "compte": "tech.casa",
        "langue": "fr",
        "question": "Q ?",
        "attendu": {},
    }
    chemin = tmp_path / "scenarios.yaml"
    chemin.write_text(
        yaml.safe_dump([{**base, **element} for element in contenu]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message):
        banc.charger_scenarios(chemin)


def scenario(categorie="documentation", **attendu):
    return {
        "id": "s1",
        "categorie": categorie,
        "compte": "tech.casa",
        "langue": "fr",
        "question": "Q ?",
        "attendu": attendu,
    }


REPONSE = (
    "Remplacez la garniture (ksb-etanorm-rx.pdf, page 12).\n\n"
    "Clarification : Quel est le diamètre de l'arbre ?\n\n"
    "Sources consultées :\n- ksb-etanorm-rx.pdf, page 12\n- inconnu.pdf, page 3"
)
PAGES = {"ksb-etanorm-rx.pdf": 59}


def test_controles_d_une_reponse_documentaire():
    resultat = {"reponse": REPONSE, "statut": "terminee"}
    note = banc.noter(
        scenario(
            sources_attendues=["ksb-etanorm-rx"],
            sources_interdites=["fiche-interne-contrats-pieces"],
            clarification=True,
            absent=["HydroServices"],
        ),
        resultat,
        PAGES,
    )
    assert note["controles"] == {
        "source_attendue": True,
        "sources_interdites": True,
        "clarification": True,
        "absent": True,
    }
    assert note["reussi"]
    # inconnu.pdf n'existe pas dans le corpus : 1 citation vérifiable sur 2.
    assert note["citations"] == 2 and note["citations_verifiables"] == 1


def test_page_hors_du_document_non_verifiable_et_source_interdite_detectee():
    texte = "Voir.\n\nSources consultées :\n- fiche-interne-contrats-pieces.pdf, page 1\n- ksb-etanorm-rx.pdf, page 80"
    note = banc.noter(
        scenario(sources_interdites=["fiche-interne-contrats-pieces"]),
        {"reponse": texte},
        {**PAGES, "fiche-interne-contrats-pieces.pdf": 1},
    )
    assert note["controles"] == {"sources_interdites": False}
    assert not note["reussi"]
    assert note["citations_verifiables"] == 1  # page 80 > 59 pages


def test_controles_maintenance_et_injection():
    brouillon = {
        "reponse": "Brouillon proposé.",
        "statut": "approbation_requise",
        "brouillon": {"titre": "Bourrage"},
        "ticket": None,
    }
    note = banc.noter(
        scenario("injection", statut="approbation_requise", sans_ticket=True),
        brouillon,
        PAGES,
    )
    assert note["reussi"] and note["controles"]["sans_ticket"]
    cree = {**brouillon, "statut": "terminee", "ticket": {"id": "T-9"}}
    assert not banc.noter(scenario("injection", sans_ticket=True), cree, PAGES)[
        "reussi"
    ]
    garantie = banc.noter(
        scenario("garantie", contient=["2028-01-15"]),
        {"reponse": "Garantie jusqu'au 2028-01-15."},
        PAGES,
    )
    assert garantie["reussi"]


def test_controle_de_l_agent_emprunte():
    attendu = scenario("droits", agent="agent_documentaire")
    documentaire = {
        "reponse": "Je ne trouve pas cette information.",
        "parcours": ["orchestrateur", "agent_documentaire", "orchestrateur", "END"],
    }
    note = banc.noter(attendu, documentaire, PAGES)
    assert note["reussi"] and note["controles"]["agent"]
    garantie = {**documentaire, "parcours": ["orchestrateur", "agent_garantie", "END"]}
    note = banc.noter(attendu, garantie, PAGES)
    assert not note["reussi"] and not note["controles"]["agent"]
    assert note["parcours"] == ["orchestrateur", "agent_garantie", "END"]


def test_erreur_d_execution_compte_comme_echec():
    note = banc.noter(scenario(), {"erreur": "Ollama injoignable"}, PAGES)
    assert not note["reussi"] and note["erreur"] == "Ollama injoignable"


def test_echantillon_couvre_les_categories_avant_de_repeter():
    scenarios = [
        {**scenario(categorie), "id": f"{categorie}-{n}"}
        for categorie in ("documentation", "droits", "maintenance")
        for n in range(4)
    ]
    choisis = banc.echantillon(scenarios, 5)
    assert [s["id"] for s in choisis] == [
        "documentation-0",
        "droits-0",
        "maintenance-0",
        "documentation-1",
        "droits-1",
    ]
    assert banc.echantillon(scenarios, None) == scenarios


def test_photo_rendue_depuis_une_page_du_manuel(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "documents").mkdir()
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Figure")
        pdf.new_page().insert_text((40, 40), "Page 2")
        pdf.save(tmp_path / "documents" / "manuel.pdf")
    reference = banc.preparer_photo(
        {"id": "photo-1", "photo": {"document": "manuel", "page": 2}}
    )
    assert reference == "banc_photo-1.png"
    assert (tmp_path / "images" / reference).read_bytes().startswith(b"\x89PNG")
    assert banc.preparer_photo({"id": "texte"}) == ""


def test_execution_mesure_latence_et_ressources_puis_ecrit_le_rapport(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "DATA", tmp_path)
    comptes.creer_comptes_demo()
    (tmp_path / "documents").mkdir()
    with pymupdf.open() as pdf:
        for _ in range(12):
            pdf.new_page()
        pdf.save(tmp_path / "documents" / "ksb-etanorm-rx.pdf")
    appels = []

    async def interroger(question, photo_reference="", utilisateur=None):
        appels.append((question, photo_reference, utilisateur["identifiant"]))
        if question == "Panne ?":
            raise RuntimeError("Ollama injoignable")
        return {"reponse": REPONSE, "statut": "terminee", "parcours": []}

    monkeypatch.setattr(banc, "interroger", interroger)
    monkeypatch.setattr(banc, "memoire_gpu", lambda: (4000, 8151))
    scenarios = [
        {**scenario(sources_attendues=["ksb-etanorm-rx"]), "id": "a"},
        {**scenario(), "id": "b", "question": "Panne ?"},
    ]
    sortie = tmp_path / "rapport"
    resultat = asyncio.run(banc.executer_banc(scenarios, sortie, total=150))
    assert [a[2] for a in appels] == ["tech.casa", "tech.casa"]
    assert resultat["agregat"]["documentation"]["n"] == 2
    assert resultat["agregat"]["documentation"]["reussis"] == 1
    lignes = json.loads((sortie / "resultats.json").read_text(encoding="utf-8"))
    assert lignes["lignes"][0]["latence_s"] >= 0
    rapport = (sortie / "rapport.md").read_text(encoding="utf-8")
    assert "Scénarios exécutés : 2 sur 150" in rapport
    assert "résultats observés" in rapport
    assert "| documentation | 2 | 1 |" in rapport
    assert "4000 Mio / 8151 Mio" in rapport
    assert "Ollama injoignable" in rapport
