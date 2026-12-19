"""Candidats, filtres des négatifs et journal des cas écartés."""

import pytest
from langchain_core.documents import Document

from aides_dataset import FausseBase, FauxEmbeddings
from maintidoc.training import dataset, negatifs


def doc(texte, page, source="epson_guide.pdf", type="texte"):
    return Document(
        page_content=texte, metadata={"source": source, "page": page, "type": type}
    )


def exemple_pour(positif, **champs):
    return {
        "id": dataset.cle_element(positif) + "_fr1",
        "question": "Que signifie le code E02 ?",
        "element": dataset.cle_element(positif),
        "groupe": dataset.cle_element(positif),
        "citation": {
            "fichier": positif.metadata["source"],
            "page": positif.metadata["page"],
        },
        "positif": {"texte": positif.page_content, "score_base": None},
        "negatifs": None,
        **champs,
    }


@pytest.fixture(autouse=True)
def sans_modele(monkeypatch):
    monkeypatch.setattr(negatifs, "embeddings", lambda: FauxEmbeddings())


def test_candidats_fusionne_bm25_et_dense():
    a = doc("Code erreur E02 : ajouter du papier", 1)
    b = doc("Nettoyer la tête d'impression", 2)
    c = doc("Ouvrir le capot du scanner", 3)
    base = FausseBase([c, b])
    resultat = negatifs.candidats(
        "Que signifie le code E02 ?", negatifs.preparer_corpus([a, b, c]), base
    )
    assert [d.page_content for d in resultat] == [
        a.page_content,
        c.page_content,
        b.page_content,
    ]
    assert base.appels == [20]


def test_filtrer_retire_positif_meme_page_et_trois_premiers(monkeypatch):
    positif = doc("Positif", 5)
    autres = [doc(f"N{i}", 10 + i) for i in range(1, 11)]
    classes = [positif, doc("Même page", 5)] + autres
    monkeypatch.setattr(
        negatifs, "noter", lambda q, textes: [0.9] + [0.1] * (len(textes) - 1)
    )
    score, negs, ecartes = negatifs.filtrer_negatifs(exemple_pour(positif), classes)
    assert score == 0.9 and ecartes == []
    assert [n["texte"] for n in negs] == [f"N{i}" for i in range(4, 11)]
    assert negs[0] == {
        "texte": "N4",
        "fichier": "epson_guide.pdf",
        "page": 14,
        "type": "texte",
        "rang": 4,
        "score_base": 0.1,
    }


def test_filtrer_retire_les_candidats_trop_proches_du_positif(monkeypatch):
    positif = doc("Positif", 5)
    classes = [doc(f"N{i}", 10 + i) for i in range(1, 7)]
    appels = []

    def noter(question, textes):
        appels.append(textes)
        return [0.8, 0.79, 0.75, 0.2]

    monkeypatch.setattr(negatifs, "noter", noter)
    _, negs, ecartes = negatifs.filtrer_negatifs(exemple_pour(positif), classes)
    assert appels == [["Positif", "N4", "N5", "N6"]]
    assert [n["texte"] for n in negs] == ["N5", "N6"]
    (ecarte,) = ecartes
    assert (
        ecarte["texte"] == "N4" and ecarte["raison"] == "score" and ecarte["rang"] == 4
    )
    assert ecarte["ratio"] == pytest.approx(0.79 / 0.8)
    assert (
        ecarte["score_positif"] == 0.8
        and ecarte["question"] == "Que signifie le code E02 ?"
    )


def test_filtrer_exclut_les_quasi_doublons_du_positif(monkeypatch):
    positif = doc("Pictogramme", 5)
    jumeau = doc("Pictogramme bis", 40)
    autres = [doc(f"N{i}", 10 + i) for i in range(1, 6)]
    groupes = {dataset.cle_element(jumeau): dataset.cle_element(positif)}
    monkeypatch.setattr(
        negatifs, "noter", lambda q, textes: [0.9] + [0.1] * (len(textes) - 1)
    )
    _, negs, ecartes = negatifs.filtrer_negatifs(
        exemple_pour(positif), [jumeau] + autres, groupes
    )
    assert "Pictogramme bis" not in [n["texte"] for n in negs]
    assert [n["texte"] for n in negs] == ["N4", "N5"]
    assert [(e["texte"], e["raison"], e["rang"]) for e in ecartes] == [
        ("Pictogramme bis", "quasi_doublon", None)
    ]


def test_completer_negatifs_ne_traite_que_les_manquants(monkeypatch):
    positif = doc("Code E02 : ajouter du papier", 5)
    corpus = negatifs.preparer_corpus(
        [positif] + [doc(f"autre {i}", 20 + i) for i in range(8)]
    )
    monkeypatch.setattr(
        negatifs, "noter", lambda q, textes: [0.9] + [0.1] * (len(textes) - 1)
    )
    a_faire, fait = exemple_pour(positif), exemple_pour(positif, negatifs=[])
    sauvegardes, journal = [], []
    base = FausseBase([doc(f"autre {i}", 20 + i) for i in range(8)])
    total = negatifs.completer_negatifs(
        [a_faire, fait],
        corpus,
        base,
        lambda: sauvegardes.append(1),
        suivi=lambda m: None,
        journal=journal.extend,
    )
    assert total == 1 and sauvegardes == [1] and journal == []
    assert a_faire["positif"]["score_base"] == 0.9 and len(a_faire["negatifs"]) == 5
    assert fait["negatifs"] == []


def test_un_exemple_train_ne_prend_pas_de_negatif_sur_une_page_val_ou_test(
    monkeypatch,
):
    p_train = next(
        p for p in range(1, 60) if dataset.partie("epson_guide.pdf", p) == "train"
    )
    p_autre = next(
        p for p in range(1, 60) if dataset.partie("epson_guide.pdf", p) != "train"
    )
    positif = doc("Positif", p_train)
    pages_train = [
        p for p in range(60, 200) if dataset.partie("epson_guide.pdf", p) == "train"
    ][:5]
    classes = [positif] + [doc(f"T{p}", p) for p in pages_train[:3]]
    classes += [doc("Page d'une autre partie", p_autre)] + [
        doc(f"T{p}", p) for p in pages_train[3:]
    ]
    parties = {
        ("epson_guide.pdf", p): dataset.partie("epson_guide.pdf", p)
        for p in [p_train, p_autre, *pages_train]
    }
    monkeypatch.setattr(
        negatifs, "noter", lambda q, textes: [0.9] + [0.1] * (len(textes) - 1)
    )
    _, negs, _ = negatifs.filtrer_negatifs(
        exemple_pour(positif, split="train"), classes, parties=parties
    )
    assert [n["page"] for n in negs] == pages_train[3:]


def test_filtrer_note_par_tranches_jusqu_a_sept_negatifs(monkeypatch):
    positif = doc("Positif", 5)
    classes = [doc(f"N{i}", 10 + i) for i in range(1, 31)]
    trop_proches = {"N5", "N6", "N7", "N8", "N9"}
    appels = []

    def noter(question, textes):
        appels.append(textes)
        return [0.9 if t in trop_proches | {"Positif"} else 0.1 for t in textes]

    monkeypatch.setattr(negatifs, "noter", noter)
    score, negs, ecartes = negatifs.filtrer_negatifs(exemple_pour(positif), classes)
    assert appels == [
        ["Positif"] + [f"N{i}" for i in range(4, 14)],
        [f"N{i}" for i in range(14, 24)],
    ]
    assert score == 0.9
    assert [n["texte"] for n in negs] == [
        "N4",
        "N10",
        "N11",
        "N12",
        "N13",
        "N14",
        "N15",
    ]
    assert [e["texte"] for e in ecartes] == ["N5", "N6", "N7", "N8", "N9"]
