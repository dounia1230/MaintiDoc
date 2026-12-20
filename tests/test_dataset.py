"""Sélection, quasi-doublons, génération des questions et fichier d'exemples."""

from collections import Counter

import httpx
import pytest

from aides_dataset import (
    BONNES,
    element,
    figure,
    pages_de_parties_differentes,
    simuler_modele,
    vecteurs_distincts,
)
from maintidoc import config
from maintidoc.training import dataset


@pytest.fixture
def donnees(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    return tmp_path


def test_cle_element_stable_et_sensible_au_contenu():
    a, b = element("Texte A " * 10), element("Texte A " * 10)
    b.metadata["version"] = "v2"
    assert dataset.cle_element(a) == dataset.cle_element(b)
    assert len(dataset.cle_element(a)) == 12
    assert dataset.cle_element(a) != dataset.cle_element(element("Texte B " * 10))


def test_partie_stable_et_repartition_80_10_10():
    assert dataset.partie("m.pdf", 7) == dataset.partie("m.pdf", 7)
    compte = Counter(dataset.partie("m.pdf", page) for page in range(2000))
    assert 0.75 <= compte["train"] / 2000 <= 0.85
    assert 0.08 <= compte["val"] / 2000 <= 0.125
    assert 0.08 <= compte["test"] / 2000 <= 0.125


def test_selection_exclut_textes_courts_sommaires_icones_et_autres_sources():
    bon = element(page=1)
    deja = element("deja " * 40, page=2)
    candidats = [
        bon,
        deja,
        element("trop court", page=3),
        element(" ".join(f"Chapitre{i}..........{i}" for i in range(35)), page=4),
        element(
            "Icône " * 40, page=5, type="figure", bbox=[0, 0, 30, 30], image="x.png"
        ),
        element(page=6, source="wilo_pompe.pdf"),
    ]
    choisis = dataset.selectionner(
        candidats, ["EPSON*"], 10, {dataset.cle_element(deja)}
    )
    assert choisis == [bon]


def test_selection_quotas_et_report_du_type_manquant():
    elements = [element(f"texte {i} " * 20, page=i) for i in range(1, 11)]
    elements += [figure(page) for page in range(11, 16)]
    choisis = dataset.selectionner(elements, ["epson*"], 10, set())
    assert Counter(e.metadata["type"] for e in choisis) == {"texte": 7, "figure": 3}


def test_selection_pages_distinctes_et_deterministe():
    elements = [element(f"meme page {i} " * 20, page=1) for i in range(4)]
    elements += [element(f"page {p} " * 20, page=p) for p in range(2, 6)]
    choisis = dataset.selectionner(elements, ["epson*"], 4, set())
    assert len({e.metadata["page"] for e in choisis}) == 4
    assert choisis == dataset.selectionner(elements, ["epson*"], 4, set())


def test_groupes_quasi_doublons():
    a, b, c = (
        element("icône A " * 20, page=1),
        element("icône B " * 20, page=2),
        element("autre " * 40, page=3),
    )
    groupes = dataset.groupes_quasi_doublons(
        [a, b, c], [[1.0, 0.0], [0.999, 0.04], [0.0, 1.0]]
    )
    cles = [dataset.cle_element(e) for e in (a, b, c)]
    assert groupes[cles[0]] == groupes[cles[1]] == min(cles[0], cles[1])
    assert groupes[cles[2]] == cles[2]


def test_parties_par_page_regroupe_les_quasi_doublons():
    p, q = pages_de_parties_differentes()
    e1, e2 = (
        element("pictogramme " * 40, page=p, source="m.pdf"),
        element("pictogramme bis " * 20, page=q, source="m.pdf"),
    )
    seul = element("isolé " * 40, page=99, source="m.pdf")
    k1, k2, k3 = (dataset.cle_element(e) for e in (e1, e2, seul))
    parties = dataset.parties_par_page(
        [e1, e2, seul], {k1: min(k1, k2), k2: min(k1, k2), k3: k3}
    )
    canonique = min(f"m.pdf:{p}", f"m.pdf:{q}")
    attendu = dataset.partie("m.pdf", int(canonique.rsplit(":", 1)[1]))
    assert parties[("m.pdf", p)] == parties[("m.pdf", q)] == attendu
    assert parties[("m.pdf", 99)] == dataset.partie("m.pdf", 99)


def test_selection_un_seul_element_par_groupe_de_quasi_doublons():
    a, b = element("icône A " * 20, page=1), element("icône B " * 20, page=2)
    c = element("autre " * 40, page=3)
    ka, kb, kc = (dataset.cle_element(e) for e in (a, b, c))
    groupes = {ka: ka, kb: ka, kc: kc}
    choisis = dataset.selectionner([a, b, c], ["epson*"], 10, set(), groupes)
    assert len(choisis) == 2 and c in choisis
    assert dataset.selectionner([a, b, c], ["epson*"], 10, {ka}, groupes) == [c]


def test_questions_valides():
    assert dataset.questions_valides(BONNES)
    assert not dataset.questions_valides(BONNES[:2] + [{**BONNES[2], "langue": "fr"}])
    assert not dataset.questions_valides(
        [{**BONNES[0], "question": "Selon ce passage, que faire ?"}] + BONNES[1:]
    )
    assert not dataset.questions_valides(
        [{**BONNES[0], "question": "E02 ?"}] + BONNES[1:]
    )
    assert not dataset.questions_valides(
        [{**BONNES[0], "reponse": "mot " * 81}] + BONNES[1:]
    )
    assert dataset.questions_valides(
        [{**BONNES[0], "question": "Comment numériser un document recto verso ?"}]
        + BONNES[1:]
    )


def test_generer_questions_prompt_et_extrait_balise(monkeypatch):
    faux = simuler_modele(monkeypatch, [BONNES])
    assert (
        dataset.generer_questions(element("Remplissez le réservoir " * 5, page=3))
        == BONNES
    )
    systeme, humain = faux.messages[0]
    assert systeme.content == dataset.SYSTEME_GENERATION
    assert "<extrait>" in humain.content and "page 3" in humain.content


def test_generer_questions_reessaie_une_fois_puis_abandonne(monkeypatch):
    mauvaises = BONNES[:2]
    simuler_modele(monkeypatch, [ValueError("json"), BONNES])
    assert dataset.generer_questions(element()) == BONNES
    simuler_modele(monkeypatch, [mauvaises, mauvaises])
    assert dataset.generer_questions(element()) is None


def test_ecriture_atomique_utf8(donnees):
    chemin = dataset.chemin_exemples()
    dataset.ecrire_exemples(chemin, [{"question": "Où est le réservoir ?"}])
    assert dataset.lire_exemples(chemin) == [{"question": "Où est le réservoir ?"}]
    assert "réservoir" in chemin.read_text(encoding="utf-8")
    assert not list(chemin.parent.glob("*.tmp"))


def test_generer_lot_ecrit_les_champs_et_reprend(monkeypatch, donnees):
    simuler_modele(monkeypatch, [BONNES] * 2)
    elements = [element("Remplissez le réservoir noir " * 8, page=3), figure(4)]

    def lancer():
        return dataset.generer_lot(
            elements,
            vecteurs_distincts(2),
            "imprimante",
            ["epson*"],
            2,
            "v1",
            suivi=lambda m: None,
        )

    assert lancer() == {"elements": 2, "exemples": 6, "ignores": 0}
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    texte = next(e for e in exemples if e["type"] == "texte" and e["langue"] == "en")
    assert texte["id"] == f"{texte['element']}_en1"
    assert texte["groupe"] == texte["element"]
    assert texte["citation"] == {"fichier": "epson_guide.pdf", "page": 3}
    assert texte["image"] is None and texte["famille"] == "imprimante"
    assert texte["positif"] == {"texte": elements[0].page_content, "score_base": None}
    assert texte["negatifs"] is None and texte["statut"] == "a_verifier"
    assert texte["verifie_par"] is None and texte["origine"] == "generee"
    assert texte["split"] == dataset.partie("epson_guide.pdf", 3)
    assert texte["generateur"] == config.CHAT_MODEL and texte["version_index"] == "v1"
    fig = next(e for e in exemples if e["type"] == "figure")
    assert fig["image"] == "processed/figures/m/page_4_figure_1.png"
    assert sorted(
        e["id"][-3:] for e in exemples if e["element"] == texte["element"]
    ) == ["en1", "fr1", "fr2"]
    assert lancer() == {"elements": 0, "exemples": 0, "ignores": 0}
    assert len(dataset.lire_exemples(dataset.chemin_exemples())) == 6


def test_generer_lot_ne_modifie_pas_les_exemples_existants(monkeypatch, donnees):
    """Les exemples existants restent intacts ; leurs quasi-doublons suivent leur partie."""
    simuler_modele(monkeypatch, [BONNES, BONNES])
    p, q = pages_de_parties_differentes("epson_guide.pdf")
    canonique = min(p, q, key=lambda page: f"epson_guide.pdf:{page}")
    existante = q if canonique == p else p
    ancien = element("pictogramme " * 40, page=existante)
    dataset.generer_lot(
        [ancien], [[1.0, 0.0]], "imprimante", ["epson*"], 1, "v1", suivi=lambda m: None
    )
    avant = dataset.chemin_exemples().read_bytes()
    # Nouvelle page : un quasi-doublon de l'ancien élément et un passage distinct.
    doublon = element("pictogramme bis " * 20, page=canonique)
    distinct = element("autre procédure " * 20, page=canonique)
    bilan = dataset.generer_lot(
        [ancien, doublon, distinct],
        [[1.0, 0.0], [0.999, 0.04], [0.0, 1.0]],
        "imprimante",
        ["epson*"],
        2,
        "v1",
        suivi=lambda m: None,
    )
    assert bilan["exemples"] == 3
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    assert dataset.chemin_exemples().read_bytes().startswith(avant)
    nouveaux = exemples[3:]
    assert {e["element"] for e in nouveaux} == {dataset.cle_element(distinct)}
    # La page canonique prend la partie de l'exemple existant, pas son propre hachage.
    assert {e["split"] for e in nouveaux} == {exemples[0]["split"]}
    assert exemples[0]["split"] != dataset.partie("epson_guide.pdf", canonique)


def test_selection_privilegie_pages_et_themes_prioritaires():
    guide = "epson_et2850_guide_fr_x.pdf"
    ordinaires = [
        element(f"Présentation générale numéro {i} " * 8, page=i, source=guide)
        for i in range(20, 40)
    ]
    prioritaires = [
        element(f"Mise en place du papier étape {i} " * 8, page=i, source=guide)
        for i in (12, 55)
    ]
    choisis = dataset.selectionner(ordinaires + prioritaires, ["epson*"], 2, set())
    assert {e.metadata["page"] for e in choisis} == {12, 55}
    pompes = [
        element(f"Caractéristiques du moteur {i} " * 8, page=i, source="ksb.pdf")
        for i in range(1, 20)
    ]
    serrage = element(
        "Couple de serrage des vis du corps de pompe : 25 Nm. " * 4,
        page=30,
        source="ksb.pdf",
    )
    (choisi,) = dataset.selectionner(pompes + [serrage], ["ksb*"], 1, set())
    assert choisi is serrage


def test_themes_prioritaires_sans_faux_amis():
    for texte in ("Appuyez sur le panneau de commande.", "Valeur par défaut : 2."):
        assert not dataset.THEMES_PRIORITAIRES.search(texte)
    for texte in ("En cas de panne, ", "Défaut d'étanchéité", "Couple : 25 Nm"):
        assert dataset.THEMES_PRIORITAIRES.search(texte)


def test_selection_plafonne_wifi_pilotes_et_numerisation_a_10_pourcent():
    themes = ["Wi-Fi", "pilote d'impression", "numérisation"]
    plafonnes = [
        element(f"Configuration {themes[i % 3]} étape {i} " * 8, page=i)
        for i in range(1, 31)
    ]
    autres = [
        element(f"Présentation du panneau {i} " * 8, page=i) for i in range(40, 70)
    ]
    choisis = dataset.selectionner(plafonnes + autres, ["epson*"], 20, set())
    assert len(choisis) == 20
    assert sum(e in plafonnes for e in choisis) == 2


def test_generer_lot_compte_les_elements_ignores(monkeypatch, donnees):
    simuler_modele(monkeypatch, [BONNES[:1], BONNES[:1]])
    bilan = dataset.generer_lot(
        [element()], [[1.0]], "imprimante", ["epson*"], 1, "v1", suivi=lambda m: None
    )
    assert bilan == {"elements": 1, "exemples": 0, "ignores": 1}


def test_generer_lot_conserve_le_travail_si_ollama_tombe(monkeypatch, donnees):
    simuler_modele(monkeypatch, [BONNES, httpx.ConnectError("refus")])
    elements = [element("premier " * 40, page=3), element("second " * 40, page=5)]
    with pytest.raises(httpx.ConnectError):
        dataset.generer_lot(
            elements,
            vecteurs_distincts(2),
            "imprimante",
            ["epson*"],
            2,
            "v1",
            suivi=lambda m: None,
        )
    assert len(dataset.lire_exemples(dataset.chemin_exemples())) == 3


def test_relancer_le_meme_lot_reprend_sans_depasser_l_objectif(monkeypatch, donnees):
    elements = [element(f"sujet{i} " * 40, page=3 + i) for i in range(4)]
    lot = dict(famille="imprimante", motifs=["epson*"], nombre=2, version="v1")
    simuler_modele(monkeypatch, [BONNES, httpx.ConnectError("refus")])
    with pytest.raises(httpx.ConnectError):
        dataset.generer_lot(
            elements, vecteurs_distincts(4), suivi=lambda m: None, **lot
        )
    simuler_modele(monkeypatch, [BONNES, BONNES, BONNES])
    bilan = dataset.generer_lot(
        elements, vecteurs_distincts(4), suivi=lambda m: None, **lot
    )
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    assert bilan["elements"] == 1
    assert len({e["element"] for e in exemples}) == 2


def test_objectif_compte_seulement_la_famille_et_les_sources(monkeypatch, donnees):
    pompe = element("roue de la pompe " * 10, page=2, source="ksb_notice.pdf")
    epson = element("réservoir encre noire " * 10, page=4)
    simuler_modele(monkeypatch, [BONNES, BONNES])
    dataset.generer_lot(
        [pompe, epson],
        vecteurs_distincts(2),
        "pompe",
        ["ksb*"],
        1,
        "v1",
        lambda m: None,
    )
    bilan = dataset.generer_lot(
        [pompe, epson],
        vecteurs_distincts(2),
        "imprimante",
        ["epson*"],
        1,
        "v1",
        lambda m: None,
    )
    assert bilan["elements"] == 1


def test_themes_maintenance_et_hors_perimetre():
    for texte in (
        "Nettoyage de la tête d'impression",
        "Alignement de la tête",
        "Transport de l'imprimante",
        "Code d'erreur E-01",
        "Remplissage de l'encre",
        "Print head cleaning",
    ):
        assert dataset.THEMES_MAINTENANCE.search(texte), texte
    for texte in ("Paramètres réseau", "Câble Ethernet", "Wi-Fi Direct", "Scanner"):
        assert dataset.THEMES_HORS_PERIMETRE.search(texte), texte
    assert not dataset.THEMES_HORS_PERIMETRE.search("Remplissez le réservoir noir.")


def test_selection_maintenance_seulement_et_sans_wifi():
    entretien = [
        element(f"Nettoyage de la tête d'impression, étape {i} " * 8, page=i)
        for i in range(1, 6)
    ]
    # Entretien et Wi-Fi à la fois : écarté, comme tout le hors-périmètre.
    melanges = [
        element(f"Wi-Fi puis nettoyage des buses, étape {i} " * 8, page=i)
        for i in range(10, 15)
    ]
    autres = [
        element(f"Présentation du panneau {i} " * 8, page=i) for i in range(20, 30)
    ]
    tous = entretien + melanges + autres
    choisis = dataset.selectionner(tous, ["epson*"], 10, set(), maintenance=True)
    assert sorted(e.metadata["page"] for e in choisis) == [1, 2, 3, 4, 5]
    assert len(dataset.selectionner(tous, ["epson*"], 10, set())) == 10


def test_selection_maintenance_sans_bonus_de_pages_du_guide_et2850():
    """Le filtre d'entretien suffit : le bonus de pages ne doit pas évincer les autres guides."""
    guide = [
        element(
            f"Nettoyage de la tête d'impression, cas {i} " * 8,
            page=160 + i,
            source="epson_et2850_guide_fr_x.pdf",
        )
        for i in range(10)
    ]
    autres = [
        element(
            f"Nettoyage de la tête d'impression, variante {i} " * 8,
            page=160 + i,
            source="epson-et4850-guide-utilisateur.pdf",
        )
        for i in range(10)
    ]
    tous = guide + autres

    def sources(**options):
        choisis = dataset.selectionner(tous, ["epson*"], 10, set(), **options)
        return {e.metadata["source"] for e in choisis}

    assert sources() == {"epson_et2850_guide_fr_x.pdf"}
    assert sources(maintenance=True) == {
        "epson_et2850_guide_fr_x.pdf",
        "epson-et4850-guide-utilisateur.pdf",
    }
