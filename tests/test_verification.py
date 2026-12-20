"""Vérification humaine des exemples dans le terminal."""

import json

import pytest

from maintidoc import config
from maintidoc.training import dataset, verification


def ex(id, split="train", **champs):
    return {
        "id": id,
        "split": split,
        "statut": "a_verifier",
        "langue": "fr",
        "type": "texte",
        "question": "Où est le bac ?",
        "reponse": "À l'avant.",
        "citation": {"fichier": "m.pdf", "page": 2},
        "image": None,
        "positif": {"texte": "Le bac est à l'avant.", "score_base": 0.7},
        "negatifs": [{"texte": "N"}],
        "verifie_par": None,
        "origine": "generee",
        **champs,
    }


def lancer(tmp_path, exemples, saisies, **options):
    chemin = tmp_path / "exemples.jsonl"
    dataset.ecrire_exemples(chemin, exemples)
    sorties, reponses = [], iter(saisies)

    def lire(invite):
        reponse = next(reponses)
        if isinstance(reponse, BaseException):
            raise reponse
        return reponse

    bilan = verification.verifier(
        chemin, "Dounia", lire=lire, ecrire=sorties.append, **options
    )
    return bilan, {e["id"]: e for e in dataset.lire_exemples(chemin)}, sorties


def test_ordre_test_val_train_et_validation(tmp_path):
    bilan, resultat, sorties = lancer(
        tmp_path, [ex("a"), ex("b", "val"), ex("c", "test")], ["v", "v", "v"]
    )
    assert bilan == {"valide": 3, "rejete": 0, "passe": 0}
    assert [ligne.split()[1] for ligne in sorties if ligne.startswith("[")] == [
        "c",
        "b",
        "a",
    ]
    assert all(
        e["statut"] == "valide" and e["verifie_par"] == "Dounia"
        for e in resultat.values()
    )


def test_rejet_puis_quitter_sauvegarde_la_progression(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a"), ex("b")], ["r", "x"])
    assert (
        resultat["a"]["statut"] == "rejete" and resultat["a"]["verifie_par"] == "Dounia"
    )
    assert resultat["b"]["statut"] == "a_verifier"


def test_correction_de_question_remet_les_negatifs_a_calculer(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a")], ["q", "Comment vider le bac ?"])
    e = resultat["a"]
    assert e["question"] == "Comment vider le bac ?" and e["origine"] == "corrigee"
    assert e["negatifs"] is None and e["positif"]["score_base"] is None
    assert e["statut"] == "valide"


def test_correction_de_reponse_garde_les_negatifs(tmp_path):
    _, resultat, _ = lancer(tmp_path, [ex("a")], ["a", "Tirez le bac vers vous."])
    assert resultat["a"]["reponse"] == "Tirez le bac vers vous."
    assert (
        resultat["a"]["negatifs"] == [{"texte": "N"}]
        and resultat["a"]["origine"] == "corrigee"
    )


@pytest.mark.parametrize("interruption", [EOFError(), KeyboardInterrupt()])
def test_fin_de_saisie_ou_ctrl_c_arrete_sans_perte(tmp_path, interruption):
    bilan, resultat, _ = lancer(tmp_path, [ex("a"), ex("b")], ["v", interruption])
    assert bilan == {"valide": 1, "rejete": 0, "passe": 0}
    assert (
        resultat["a"]["statut"] == "valide" and resultat["b"]["statut"] == "a_verifier"
    )


def test_image_ouverte_puis_meme_exemple(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    image = tmp_path / "processed" / "figures" / "m" / "p.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    ouverts = []
    _, resultat, _ = lancer(
        tmp_path,
        [ex("a", image="processed/figures/m/p.png")],
        ["i", "z", "v"],
        ouvrir=ouverts.append,
    )
    assert ouverts == [tmp_path / "processed" / "figures" / "m" / "p.png"]
    assert resultat["a"]["statut"] == "valide"


def test_deja_verifies_ignores_et_nom_obligatoire(tmp_path):
    bilan, _, sorties = lancer(tmp_path, [ex("a", statut="valide")], [])
    assert bilan == {"valide": 0, "rejete": 0, "passe": 0}
    with pytest.raises(ValueError):
        verification.verifier(tmp_path / "exemples.jsonl", "  ")


def test_affiche_question_passage_reponse_courte_et_citation(tmp_path):
    _, _, sorties = lancer(tmp_path, [ex("a")], ["s"])
    assert "Question : Où est le bac ?" in sorties
    assert "Réponse courte : À l'avant." in sorties
    assert "Citation : m.pdf, page 2" in sorties
    assert "Passage : Le bac est à l'avant." in sorties


def test_reponse_corrigee_utilisee_dans_l_export_qwen_vl(tmp_path):
    from maintidoc.training import exports

    identifiant = next(
        c * 12 for c in "fedcba9876543210" if not exports.sans_reponse(c * 12)
    )
    exemple = ex(
        identifiant,
        element=identifiant,
        famille="imprimante",
        negatifs=[
            {"texte": "N", "fichier": "m.pdf", "page": 9, "type": "texte", "rang": 4}
        ],
    )
    _, resultat, _ = lancer(tmp_path, [exemple], ["a", "Tirez le bac vers vous."])
    sortie = tmp_path / "export"
    exports.exporter_llamafactory(list(resultat.values()), sortie)
    (entree,) = json.loads((sortie / "maintidoc_train.json").read_text("utf-8"))
    assistant = json.loads(entree["messages"][-1]["content"])
    assert assistant["reponse"] == "Tirez le bac vers vous."
    assert assistant["sources"][0] == {"source": "m.pdf", "page": 2, "figure": None}


def passage(texte):
    return {"texte": texte, "score_base": None}


def test_hors_perimetre_par_la_question_ou_par_un_passage_sans_maintenance():
    exemples = [
        ex("wifi", question="Comment connecter l'imprimante au Wi-Fi ?"),
        ex("reseau", question="Comment réinitialiser les paramètres réseau ?"),
        # Le passage cite le scanner, mais la question porte sur l'entretien.
        ex(
            "tete",
            question="Comment nettoyer la tête d'impression ?",
            positif=passage("Soulevez l'unité du scanner, puis lancez le nettoyage."),
        ),
        ex(
            "windows",
            question="Comment ouvrir les propriétés de l'imprimante sous Windows ?",
            positif=passage("Accédez au pilote d'impression depuis le panneau."),
        ),
        ex("encre", question="Comment remplir le réservoir d'encre ?"),
    ]
    assert [verification.hors_perimetre(e) for e in exemples] == [
        True,
        True,
        False,
        True,
        False,
    ]


def jeu_wifi():
    wifi = [
        ex(
            f"w{i:02d}",
            famille="imprimante",
            question=f"Comment activer le Wi-Fi {i} ?",
        )
        for i in range(30)
    ]
    autres = [
        ex("tete", famille="imprimante", question="Comment nettoyer la tête ?"),
        ex("pompe", famille="pompe", question="Comment raccorder la pompe au réseau ?"),
        ex(
            "humain",
            famille="imprimante",
            question="Comment activer le Wi-Fi ?",
            statut="valide",
            verifie_par="Dounia",
        ),
    ]
    return wifi + autres


def test_rejet_hors_perimetre_garde_10_pourcent_et_trace_la_regle():
    exemples = jeu_wifi()
    bilan = verification.rejeter_hors_perimetre(exemples, "imprimante")
    assert bilan == {"candidats": 30, "gardes": 3, "rejetes": 27}
    par_id = {e["id"]: e for e in exemples}
    rejetes = [e for e in exemples if e["statut"] == "rejete"]
    assert len(rejetes) == 27
    assert all(
        e["motif"] == "hors_perimetre_maintenance"
        and e["verifie_par"] == verification.REGLE_AUTOMATIQUE
        for e in rejetes
    )
    # Hors de la règle : une autre famille, une question d'entretien, une décision humaine.
    assert par_id["tete"]["statut"] == par_id["pompe"]["statut"] == "a_verifier"
    assert par_id["humain"]["statut"] == "valide"
    assert par_id["humain"]["verifie_par"] == "Dounia"


def test_rejet_hors_perimetre_reproductible_et_idempotent():
    premier, second = jeu_wifi(), jeu_wifi()
    verification.rejeter_hors_perimetre(premier, "imprimante")
    verification.rejeter_hors_perimetre(second, "imprimante")
    gardes = {e["id"] for e in premier if e["statut"] == "a_verifier"}
    assert gardes == {e["id"] for e in second if e["statut"] == "a_verifier"}
    bilan = verification.rejeter_hors_perimetre(premier, "imprimante")
    assert bilan == {"candidats": 30, "gardes": 3, "rejetes": 0}
    assert gardes == {e["id"] for e in premier if e["statut"] == "a_verifier"}
    autre = jeu_wifi()
    verification.rejeter_hors_perimetre(autre, "imprimante", graine=7)
    assert gardes != {e["id"] for e in autre if e["statut"] == "a_verifier"}


def jeu_lots():
    # Deux questions par passage : elles doivent rester dans le même lot.
    return [
        ex(f"e{i:02d}_{langue}", element=f"e{i:02d}", famille="imprimante")
        for i in range(20)
        for langue in ("fr1", "en1")
    ]


def test_lots_complets_disjoints_et_stables():
    exemples = jeu_lots()
    lots = [verification.lot_de(e, 4) for e in exemples]
    assert set(lots) == {1, 2, 3, 4}
    assert lots == [verification.lot_de(e, 4) for e in jeu_lots()]
    par_element = {}
    for exemple, lot in zip(exemples, lots):
        par_element.setdefault(exemple["element"], set()).add(lot)
    assert all(len(lots) == 1 for lots in par_element.values())


def test_verifier_un_seul_lot(tmp_path):
    exemples = jeu_lots()
    du_lot = [e["id"] for e in exemples if verification.lot_de(e, 2) == 1]
    bilan, resultat, sorties = lancer(
        tmp_path, exemples, ["v"] * len(du_lot), lot=(1, 2)
    )
    assert sorties[0] == f"{len(du_lot)} exemples à vérifier dans le lot 1/2."
    assert bilan["valide"] == len(du_lot)
    valides = {i for i, e in resultat.items() if e["statut"] == "valide"}
    assert valides == set(du_lot)


def verifier_fichier(chemin, par, saisies):
    reponses = iter(saisies)
    return verification.verifier(
        chemin, par, lire=lambda invite: next(reponses), ecrire=lambda m: None
    )


def test_lots_exportes_puis_decisions_fusionnees(tmp_path):
    principal = tmp_path / "exemples.jsonl"
    dataset.ecrire_exemples(principal, jeu_lots() + [ex("fait", statut="valide")])
    fichiers = verification.exporter_lots(
        dataset.lire_exemples(principal), 2, tmp_path / "lots"
    )
    assert [chemin.name for chemin, _ in fichiers] == [
        "lot-1-sur-2.jsonl",
        "lot-2-sur-2.jsonl",
    ]
    assert sum(nombre for _, nombre in fichiers) == 40
    (lot1, n1), (lot2, n2) = fichiers
    verifier_fichier(lot1, "Amine", ["q", "Où se trouve le bac papier ?"] + ["v"] * n1)
    verifier_fichier(lot2, "Sara", ["r"] + ["s"] * n2)
    bilan = verification.fusionner(principal, [lot1, lot2])
    assert bilan == {
        "fusionnes": n1 + 1,
        "deja": 0,
        "conflits": [],
        "inconnus": [],
        "sans_nom": [],
    }
    resultat = {e["id"]: e for e in dataset.lire_exemples(principal)}
    corrige = next(e for e in resultat.values() if e["origine"] == "corrigee")
    assert corrige["question"] == "Où se trouve le bac papier ?"
    assert corrige["verifie_par"] == "Amine" and corrige["negatifs"] is None
    rejete = [e for e in resultat.values() if e["statut"] == "rejete"]
    assert len(rejete) == 1 and rejete[0]["verifie_par"] == "Sara"
    # Les exemples passés restent à vérifier, la décision existante est intacte.
    assert sum(e["statut"] == "a_verifier" for e in resultat.values()) == n2 - 1
    assert resultat["fait"]["statut"] == "valide"


def test_fusion_conflits_inconnus_sans_nom_et_idempotence(tmp_path):
    principal = tmp_path / "exemples.jsonl"
    dataset.ecrire_exemples(
        principal,
        [ex("a"), ex("b"), ex("c", statut="rejete", verifie_par="Sara")],
    )
    lot = tmp_path / "lot.jsonl"
    dataset.ecrire_exemples(
        lot,
        [
            ex("a", statut="valide", verifie_par="Amine"),
            ex("b", statut="valide", verifie_par=None),
            ex("c", statut="valide", verifie_par="Amine"),
            ex("z", statut="valide", verifie_par="Amine"),
        ],
    )
    bilan = verification.fusionner(principal, [lot])
    assert bilan == {
        "fusionnes": 1,
        "deja": 0,
        "conflits": ["c"],
        "inconnus": ["z"],
        "sans_nom": ["b"],
    }
    resultat = {e["id"]: e for e in dataset.lire_exemples(principal)}
    assert (
        resultat["c"]["statut"] == "rejete" and resultat["c"]["verifie_par"] == "Sara"
    )
    assert resultat["b"]["statut"] == "a_verifier"
    assert verification.fusionner(principal, [lot])["deja"] == 1


def test_image_absente_de_la_machine_signalee_sans_arret(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    ouverts = []
    _, resultat, sorties = lancer(
        tmp_path,
        [ex("a", image="processed/figures/m/absente.png")],
        ["i", "v"],
        ouvrir=ouverts.append,
    )
    assert ouverts == []
    assert (
        "Image absente sur cette machine : processed/figures/m/absente.png" in sorties
    )
    assert resultat["a"]["statut"] == "valide"
