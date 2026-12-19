"""Exports reranker et LLaMA-Factory, et schéma de réponse partagé."""

import json

import pytest

from maintidoc import config
from maintidoc.api.schemas import ReponseDocumentaire
from maintidoc.training import exports


def ex(
    id, split="train", statut="valide", image=None, negs=3, type="texte", langue="fr"
):
    return {
        "id": id,
        "element": id[:12],
        "split": split,
        "statut": statut,
        "langue": langue,
        "famille": "imprimante",
        "type": type,
        "question": "Où est le réservoir ?",
        "reponse": "À droite.",
        "citation": {"fichier": "epson_guide.pdf", "page": 4},
        "image": image,
        "positif": {"texte": "Le réservoir est à droite.", "score_base": 0.9},
        "negatifs": None
        if negs is None
        else [
            {
                "texte": f"N{i}",
                "fichier": "epson_guide.pdf",
                "page": 10 + i,
                "type": "texte",
                "rang": 4 + i,
                "score_base": 0.1,
            }
            for i in range(negs)
        ],
        "verifie_par": "Dounia",
        "origine": "generee",
    }


AVEC_REPONSE = next(
    c * 12 for c in "fedcba9876543210" if not exports.sans_reponse(c * 12)
)
SANS_REPONSE = next(
    f"{n:012d}" for n in range(1000) if exports.sans_reponse(f"{n:012d}")
)


def lignes(chemin):
    return [
        json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()
    ]


def test_export_reranker_par_partie_et_valides_seulement(tmp_path):
    exemples = [
        ex("a" * 12),
        ex("b" * 12, "test"),
        ex("c" * 12, statut="rejete"),
        ex("d" * 12, "val", negs=0),
    ]
    assert exports.exporter_reranker(exemples, tmp_path) == {
        "train": 1,
        "val": 0,
        "test": 1,
    }
    assert lignes(tmp_path / "train.jsonl") == [
        {
            "query": "Où est le réservoir ?",
            "pos": ["Le réservoir est à droite."],
            "neg": ["N0", "N1", "N2"],
        }
    ]
    assert (tmp_path / "val.jsonl").read_text(encoding="utf-8") == ""
    assert "réservoir" in (tmp_path / "train.jsonl").read_text(encoding="utf-8")


def test_export_refuse_si_negatifs_a_recalculer():
    with pytest.raises(ValueError, match="maintidoc-dataset negatifs"):
        exports.verifier_negatifs([ex("a" * 12, negs=None)])


def test_sans_reponse_environ_15_pourcent():
    part = sum(exports.sans_reponse(f"{n:012d}") for n in range(2000)) / 2000
    assert 0.12 <= part <= 0.18


def test_export_llamafactory_messages_images_et_reponse_structuree(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "DATA", tmp_path)
    image = tmp_path / "processed" / "figures" / "m" / "p.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    sortie = tmp_path / "llamafactory"
    exemple = ex(AVEC_REPONSE, image="processed/figures/m/p.png", type="figure")
    assert exports.exporter_llamafactory([exemple], sortie) == {
        "train": 1,
        "val": 0,
        "test": 0,
        "sans_reponse": 0,
    }
    (entree,) = json.loads(
        (sortie / "maintidoc_train.json").read_text(encoding="utf-8")
    )
    systeme, utilisateur, assistant = entree["messages"]
    assert [m["role"] for m in entree["messages"]] == ["system", "user", "assistant"]
    assert systeme["content"] == exports.SYSTEME_REPONSE
    assert utilisateur["content"].startswith("<image>\n")
    assert utilisateur["content"].endswith("Question : Où est le réservoir ?")
    assert (
        sum(ligne.startswith("[") for ligne in utilisateur["content"].splitlines()) == 3
    )
    assert (
        "(epson_guide.pdf, p. 4, figure processed/figures/m/p.png)\n"
        in (utilisateur["content"])
    )
    assert json.loads(assistant["content"]) == {
        "reponse": "À droite.",
        "sources": [
            {
                "source": "epson_guide.pdf",
                "page": 4,
                "figure": "processed/figures/m/p.png",
            }
        ],
        "incertitude": None,
        "clarification": None,
    }
    ReponseDocumentaire.model_validate_json(assistant["content"])
    assert entree["images"] == [f"images/{AVEC_REPONSE[:12]}.png"]
    assert (sortie / "images" / f"{AVEC_REPONSE[:12]}.png").read_bytes() == b"png"
    info = json.loads((sortie / "dataset_info.json").read_text(encoding="utf-8"))
    assert set(info) == {"maintidoc_train", "maintidoc_val", "maintidoc_test"}
    assert info["maintidoc_train"] == {
        "file_name": "maintidoc_train.json",
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
            "system_tag": "system",
        },
    }


@pytest.mark.parametrize("langue", ["fr", "en"])
def test_export_llamafactory_exemple_sans_reponse(tmp_path, langue):
    exemple = ex(
        SANS_REPONSE,
        image="processed/figures/absente.png",
        type="figure",
        langue=langue,
    )
    assert exports.exporter_llamafactory([exemple], tmp_path)["sans_reponse"] == 1
    (entree,) = json.loads(
        (tmp_path / "maintidoc_train.json").read_text(encoding="utf-8")
    )
    utilisateur, assistant = (
        entree["messages"][1]["content"],
        entree["messages"][2]["content"],
    )
    assert "<image>" not in utilisateur and entree["images"] == []
    assert "Le réservoir est à droite." not in utilisateur
    assert sum(ligne.startswith("[") for ligne in utilisateur.splitlines()) == 3
    assert json.loads(assistant) == {
        "reponse": exports.INTROUVABLE[langue],
        "sources": [],
        "incertitude": exports.INCERTITUDE[langue],
        "clarification": exports.CLARIFICATION[langue],
    }


def test_export_llamafactory_texte_sans_image_et_deterministe(tmp_path):
    def exporter():
        exports.exporter_llamafactory([ex(AVEC_REPONSE)], tmp_path)
        return (tmp_path / "maintidoc_train.json").read_text(encoding="utf-8")

    premier = exporter()
    (entree,) = json.loads(premier)
    assert entree["images"] == [] and "<image>" not in entree["messages"][1]["content"]
    assert "(epson_guide.pdf, p. 4)\n" in entree["messages"][1]["content"]
    assert exporter() == premier


def test_export_llamafactory_image_absente(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pytest.raises(ValueError, match="Image introuvable"):
        exports.exporter_llamafactory(
            [ex(AVEC_REPONSE, image="processed/figures/x.png")], tmp_path / "lf"
        )


def test_export_essai_technique_prend_aussi_les_exemples_a_verifier(tmp_path):
    exemples = [
        ex("a" * 12),
        ex("b" * 12, statut="a_verifier"),
        ex("c" * 12, statut="rejete"),
        ex("d" * 12, statut="a_verifier", negs=None),
    ]
    assert exports.exporter_reranker(exemples, tmp_path / "officiel")["train"] == 1
    assert (
        exports.exporter_reranker(exemples, tmp_path / "essai", essai_technique=True)[
            "train"
        ]
        == 2
    )


def test_export_llamafactory_signale_un_essai_technique(tmp_path):
    exemples = [ex(AVEC_REPONSE), ex("b" * 12, statut="a_verifier")]
    officiel = exports.exporter_llamafactory(exemples, tmp_path / "officiel")
    essai = exports.exporter_llamafactory(
        exemples, tmp_path / "essai", essai_technique=True
    )
    assert (officiel["train"], essai["train"]) == (1, 2)
    # Le script d'entraînement recopie cette provenance dans sa fiche.
    provenance = json.loads((tmp_path / "essai" / "export.json").read_text("utf-8"))
    assert provenance["essai_technique"] is True and provenance["train"] == 2
    officielle = json.loads((tmp_path / "officiel" / "export.json").read_text("utf-8"))
    assert officielle["essai_technique"] is False


def test_export_llamafactory_metadonnees_alignees(tmp_path):
    # LLaMA-Factory ne lit pas ce fichier ; l'évaluation y trouve langue et identifiant.
    exemples = [ex(AVEC_REPONSE, langue="en"), ex(SANS_REPONSE), ex("c" * 12, "val")]
    exports.exporter_llamafactory(exemples, tmp_path)
    meta = json.loads((tmp_path / "metadonnees_train.json").read_text("utf-8"))
    entrees = json.loads((tmp_path / "maintidoc_train.json").read_text("utf-8"))
    assert len(meta) == len(entrees) == 2
    assert meta[0] == {
        "id": AVEC_REPONSE,
        "langue": "en",
        "famille": "imprimante",
        "type": "texte",
        "sans_reponse": False,
    }
    assert meta[1]["sans_reponse"] is True
    info = json.loads((tmp_path / "dataset_info.json").read_text("utf-8"))
    assert all("metadonnees" not in v["file_name"] for v in info.values())
