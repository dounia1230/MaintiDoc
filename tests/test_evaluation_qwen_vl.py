"""Évaluation de Qwen2.5-VL : JSON du schéma, citations, langue et clarification."""

import json

import pytest

from maintidoc.training import evaluate_qwen_vl as ev

SOURCE = {"source": "epson_guide.pdf", "page": 4, "figure": None}


def reponse(texte="Ouvrez le capot du réservoir.", sources=(SOURCE,), **champs):
    return json.dumps({"reponse": texte, "sources": list(sources), **champs})


AVEC = {"langue": "fr", "introuvable": False, "citations": [["epson_guide.pdf", 4]]}
SANS = {"langue": "en", "introuvable": True, "citations": []}


def test_langue_du_texte():
    assert ev.langue_du_texte("Ouvrez le capot et retirez la cartouche.") == "fr"
    assert ev.langue_du_texte("Open the cover and remove the cartridge.") == "en"
    assert ev.langue_du_texte("À droite.") == "fr"
    assert ev.langue_du_texte("OK") is None


def test_analyser_reponse_selon_le_schema_de_l_api():
    assert ev.analyser_reponse(reponse()).sources[0].page == 4
    # Un bloc ```json autour de l'objet reste accepté ; une phrase autour, non.
    assert ev.analyser_reponse(f"```json\n{reponse()}\n```") is not None
    assert ev.analyser_reponse(f"Voici la réponse : {reponse()}") is None
    assert ev.analyser_reponse('{"sources": []}') is None


def test_noter_une_question_avec_reponse():
    juste = ev.noter(reponse(), AVEC)
    assert juste == {
        "json_valide": True,
        "citation_correcte": True,
        "citations_predites": 1,
        "citations_justes": 1,
        "langue_respectee": True,
        "refus_a_tort": False,
        "clarification_correcte": None,
    }
    autre = {"source": "epson_guide.pdf", "page": 9, "figure": None}
    faux = ev.noter(reponse(sources=[autre, {**autre, "page": 2}]), AVEC)
    assert faux["citation_correcte"] is False
    assert (faux["citations_justes"], faux["citations_predites"]) == (0, 2)
    assert ev.noter(reponse(sources=[]), AVEC)["refus_a_tort"] is True
    assert ev.noter(reponse("Open the ink cover."), AVEC)["langue_respectee"] is False
    invalide = ev.noter("Le réservoir est à droite.", AVEC)
    assert invalide["json_valide"] is False and invalide["citation_correcte"] is False
    assert invalide["langue_respectee"] is False
    # Le refus à tort ne se mesure que sur une sortie lisible : un JSON invalide
    # n'est pas un refus, et ne doit pas non plus compter comme une bonne réponse.
    assert invalide["refus_a_tort"] is None


def test_noter_une_question_introuvable():
    bien = reponse(
        "I cannot find this in the documentation.",
        sources=[],
        clarification="Could you specify the printer model?",
    )
    assert ev.noter(bien, SANS)["clarification_correcte"] is True
    assert ev.noter(bien, SANS)["citation_correcte"] is None
    # Citer une source pour une réponse absente des extraits, c'est l'inventer.
    invente = reponse("The tank is on the right.", clarification="Which model?")
    assert ev.noter(invente, SANS)["clarification_correcte"] is False
    muet = reponse("I cannot find this.", sources=[])
    assert ev.noter(muet, SANS)["clarification_correcte"] is False


def ecrire_test(dossier, avec_metadonnees=True, essai=True):
    dossier.mkdir(parents=True, exist_ok=True)

    def entree(question, attendu):
        return {
            "messages": [
                {"role": "system", "content": "S"},
                {
                    "role": "user",
                    "content": f"Extraits :\n\n[1] (x)\nT\n\nQuestion : {question}",
                },
                {"role": "assistant", "content": attendu},
            ],
            "images": [],
        }

    entrees = [
        entree("Où est le réservoir ?", reponse()),
        entree("Where is the fuse?", reponse("I cannot find it.", sources=[])),
    ]
    (dossier / "maintidoc_test.json").write_text(json.dumps(entrees), "utf-8")
    if avec_metadonnees:
        meta = [
            {
                "id": "q1",
                "langue": "fr",
                "famille": "f",
                "type": "texte",
                "sans_reponse": False,
            },
            {
                "id": "q2",
                "langue": "en",
                "famille": "f",
                "type": "texte",
                "sans_reponse": True,
            },
        ]
        (dossier / "metadonnees_test.json").write_text(json.dumps(meta), "utf-8")
    (dossier / "export.json").write_text(
        json.dumps({"essai_technique": essai}), "utf-8"
    )


def test_charger_le_test_et_ses_references(tmp_path):
    ecrire_test(tmp_path)
    questions, export = ev.charger_test(tmp_path)
    assert export == {"essai_technique": True}
    assert [q["id"] for q in questions] == ["q1", "q2"]
    assert questions[0]["reference"] == AVEC
    assert questions[1]["reference"] == SANS
    assert questions[0]["messages"][-1]["role"] == "assistant"
    with pytest.raises(ValueError, match="exporter"):
        ev.charger_test(
            ecrire_test(tmp_path / "ancien", avec_metadonnees=False)
            or tmp_path / "ancien"
        )


def test_agreger_et_tableau_markdown():
    lignes = [
        {"configuration": "3b", "introuvable": False, **ev.noter(reponse(), AVEC)},
        {"configuration": "3b", "introuvable": True, **ev.noter("x", SANS)},
        {"configuration": "7b", "introuvable": False, **ev.noter("x", AVEC)},
    ]
    agregat = ev.agreger(lignes)
    assert agregat["3b"]["json_valide"] == 0.5
    assert agregat["3b"]["citation_correcte"] == 1.0
    assert agregat["3b"]["clarification_correcte"] == 0.0
    assert agregat["7b"]["precision_citations"] is None
    assert agregat["7b"]["clarification_correcte"] is None
    tableau = ev.tableau_markdown(agregat)
    assert tableau.splitlines()[0].startswith("| Configuration | n | JSON valide |")
    assert "| Qwen2.5-VL-3B de base | 2 | 50,0 % | 100,0 % |" in tableau
    assert "| Qwen2.5-VL-7B de base | 1 | 0,0 % |" in tableau


def test_evaluer_ecrit_le_tableau_et_reprend_les_generations(tmp_path, monkeypatch):
    ecrire_test(tmp_path / "export")
    adaptateur = tmp_path / "lora"
    adaptateur.mkdir()
    (adaptateur / "adapter_model.safetensors").write_bytes(b"poids")
    appels = []

    def fausse_generation(cle, options, questions, suivi):
        appels.append(cle)
        return [
            reponse(),
            reponse("I cannot find it.", sources=[], clarification="Which?"),
        ]

    monkeypatch.setattr(ev, "_generer", fausse_generation)
    argv = [
        "--export",
        str(tmp_path / "export"),
        "--adaptateur",
        str(adaptateur),
        "--out",
        str(tmp_path / "eval"),
    ]
    sortie = ev.evaluer(ev.analyseur().parse_args(argv), suivi=lambda m: None)
    assert appels == ["3b", "3b-lora", "7b"]
    texte = (sortie / "evaluation.md").read_text(encoding="utf-8")
    assert "Essai technique" in texte and "Qwen2.5-VL-3B + LoRA" in texte
    resultat = json.loads((sortie / "evaluation.json").read_text(encoding="utf-8"))
    assert resultat["agregat"]["3b-lora"]["clarification_correcte"] == 1.0
    # Relancée, l'évaluation réutilise les générations déjà faites.
    ev.evaluer(ev.analyseur().parse_args(argv), suivi=lambda m: None)
    assert appels == ["3b", "3b-lora", "7b"]


def test_configuration_lora_sans_adaptateur_refusee(tmp_path):
    ecrire_test(tmp_path / "export")
    options = ev.analyseur().parse_args(["--export", str(tmp_path / "export")])
    with pytest.raises(ValueError, match="adaptateur"):
        ev.evaluer(options, suivi=lambda m: None)
