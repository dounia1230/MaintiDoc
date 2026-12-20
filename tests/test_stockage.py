"""Contrat Qdrant réel : mémoire, disque et serveur HTTP optionnel."""

import os
from uuid import uuid4

import pytest
from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient, models

from maintidoc.retrieval import vector_store

MODES = ["memoire", "disque"]
if os.getenv("RUN_QDRANT_TESTS") == "1":
    MODES.append("serveur")


@pytest.fixture(params=MODES)
def client(monkeypatch, tmp_path, request):
    prefixe = "test_maintidoc_" + uuid4().hex
    if request.param == "serveur":
        qdrant = QdrantClient(
            url=vector_store.QDRANT_URL, api_key=vector_store.QDRANT_API_KEY
        )
    elif request.param == "disque":
        qdrant = QdrantClient(path=str(tmp_path / "qdrant"))
    else:
        qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(vector_store, "client_qdrant", lambda: qdrant)
    monkeypatch.setattr(vector_store, "QDRANT_PREFIX", prefixe)
    yield qdrant
    if request.param == "serveur":
        for collection in qdrant.get_collections().collections:
            if collection.name.startswith(prefixe + "_"):
                qdrant.delete_collection(collection.name)
    qdrant.close()


def noeud(version="v1", source="manuel.pdf", **metadata):
    return TextNode(
        text="Code E02 : ajouter du papier",
        embedding=[1.0, 0.0, 0.0],
        metadata={"version": version, "source": source, "page": 4, **metadata},
    )


def test_versions_communes_metadonnees_et_filtres(client):
    textes = vector_store.IndexQdrant("textes", 3)
    images = vector_store.IndexQdrant("images", 3)
    tableau = noeud(type="tableau", lignes=[["Code", "Action"], ["E02", "Papier"]])
    textes.ajouter([tableau])
    images.ajouter([noeud(type="figure", image="figures/schema.png")])
    assert vector_store.etat_index() is None
    assert textes.documents() == images.documents() == []
    vector_store.publier_index("v1", {"passages": 0, "tableaux": 1, "figures": 1})
    assert textes.documents()[0].metadata["lignes"][1] == ["E02", "Papier"]
    assert textes.proches([1.0, 0.0, 0.0])[0].metadata["page"] == 4
    assert textes.documents(criteres={"page": 4})
    assert not textes.documents(criteres={"page": 9})
    assert not textes.proches([1.0, 0.0, 0.0], sources={"autre.pdf"})
    textes.ajouter([noeud(version="v2", source="nouveau.pdf")])
    assert textes.documents()[0].metadata["version"] == "v1"
    assert images.documents()[0].metadata["version"] == "v1"
    images.ajouter([noeud(version="v2", type="figure")])
    vector_store.publier_index("v2", {"passages": 1, "tableaux": 0, "figures": 1})
    assert textes.documents()[0].metadata["source"] == "nouveau.pdf"
    assert images.documents()[0].metadata["version"] == "v2"
    textes.supprimer("v1")
    images.supprimer("v1")
    assert not textes.documents(version="v1")
    assert textes.documents() and images.documents()
    assert vector_store.etat_index()["embedding_model"] == vector_store.EMBEDDING_MODEL


def test_pagination_et_ajout_idempotent(client):
    index = vector_store.IndexQdrant("pagination", 3)
    noeuds = [noeud(page=i) for i in range(300)]
    index.ajouter(noeuds[:150])
    index.ajouter(noeuds[150:])
    index.ajouter(noeuds[:1])
    vector_store.publier_index("v1", {"passages": 300})
    assert len(index.documents()) == 300
    assert {d.metadata["page"] for d in index.documents()} == set(range(300))


def test_manuels_indexes_liste_les_sources_de_la_version_active(client, monkeypatch):
    base = vector_store.IndexQdrant("passages", 3)
    monkeypatch.setattr(vector_store, "base_documentaire", lambda: base)
    assert vector_store.manuels_indexes() == []
    base.ajouter(
        [
            noeud("v1", "B.pdf"),
            noeud("v1", "A.pdf"),
            noeud("v1", "A.pdf", type="figure"),
            noeud("v2", "C.pdf"),
        ]
    )
    vector_store.publier_index("v1", {"passages": 2})
    assert vector_store.manuels_indexes() == ["A.pdf", "B.pdf"]
    vector_store.publier_index("v2", {"passages": 1})
    assert vector_store.manuels_indexes() == ["C.pdf"]


def test_dimension_incorrecte_necrit_rien(client):
    index = vector_store.IndexQdrant("dimension", 3)
    incorrect = noeud()
    incorrect.embedding = [1.0, 0.0]
    with pytest.raises(ValueError, match="dimension 2"):
        index.ajouter([noeud(), incorrect])
    assert not index.documents(version="v1")
    with pytest.raises(ValueError, match="dimension 2"):
        index.proches([1.0, 0.0])
    with pytest.raises(ValueError, match="incompatible"):
        vector_store.IndexQdrant("dimension", 4)


def test_changement_modele_isole_index_et_publication(client, monkeypatch):
    ancien = vector_store.IndexQdrant("textes", 3)
    ancien.ajouter([noeud()])
    vector_store.publier_index("v1", {"passages": 1})
    monkeypatch.setattr(vector_store, "EMBEDDING_MODEL", "autre-modele")
    nouveau = vector_store.IndexQdrant("textes", 3)
    assert nouveau.collection != ancien.collection
    assert vector_store.etat_index() is None
    assert not nouveau.documents()


def test_collection_preexistante_de_mauvaise_dimension(client):
    nom = f"{vector_store.QDRANT_PREFIX}_incompatible_{vector_store.cle_index()}"
    client.create_collection(
        nom, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    with pytest.raises(ValueError, match="incompatible"):
        vector_store.IndexQdrant("incompatible", 3)


def test_persistance_apres_reouverture(tmp_path, monkeypatch):
    chemin = str(tmp_path / "persistant")
    premier = QdrantClient(path=chemin)
    monkeypatch.setattr(vector_store, "client_qdrant", lambda: premier)
    index = vector_store.IndexQdrant("persistance", 3)
    index.ajouter([noeud()])
    vector_store.publier_index("v1", {"passages": 1})
    premier.close()
    second = QdrantClient(path=chemin)
    monkeypatch.setattr(vector_store, "client_qdrant", lambda: second)
    try:
        assert vector_store.etat_index()["version"] == "v1"
        assert (
            index.proches([1.0, 0.0, 0.0])[0].page_content
            == "Code E02 : ajouter du papier"
        )
    finally:
        second.close()


def test_documents_et_vecteurs_de_la_version_active(client):
    index = vector_store.IndexQdrant("vecteurs", 3)
    index.ajouter([noeud(), noeud(version="v2", page=5)])
    vector_store.publier_index("v1", {"passages": 1})
    ((document, vecteur),) = index.documents_et_vecteurs()
    assert document.metadata["version"] == "v1"
    assert vecteur == pytest.approx([1.0, 0.0, 0.0])


def test_filtre_par_droits_d_acces(client):
    textes = vector_store.IndexQdrant("textes", 3)
    textes.ajouter(
        [
            TextNode(
                id_=f"v1_{droits}",
                text=f"Passage {droits}",
                embedding=[1.0, 0.0, 0.0],
                metadata={
                    "version": "v1",
                    "source": f"{droits}.pdf",
                    "page": 1,
                    "droits_acces": droits,
                },
            )
            for droits in ("technicien", "chef_equipe")
        ]
    )
    vector_store.publier_index("v1", {"passages": 2, "tableaux": 0, "figures": 0})

    def sources(documents):
        return {d.metadata["source"] for d in documents}

    assert sources(textes.documents()) == {"technicien.pdf", "chef_equipe.pdf"}
    assert sources(textes.documents(droits=["technicien"])) == {"technicien.pdf"}
    assert sources(textes.proches([1.0, 0.0, 0.0], droits=["technicien"])) == {
        "technicien.pdf"
    }
    assert (
        len(textes.proches([1.0, 0.0, 0.0], droits=["technicien", "chef_equipe"])) == 2
    )
    assert textes.documents(droits=[]) == []
    assert textes.sources("v1", droits=["technicien"]) == ["technicien.pdf"]


def test_proches_donne_la_similarite(client):
    textes = vector_store.IndexQdrant("textes", 3)
    textes.ajouter([noeud()])
    vector_store.publier_index("v1", {"passages": 1, "tableaux": 0, "figures": 0})
    (document,) = textes.proches([1.0, 0.0, 0.0])
    assert document.metadata["score"] == pytest.approx(1.0)
    assert "score" not in textes.documents()[0].metadata
