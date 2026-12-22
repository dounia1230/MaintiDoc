"""Extraction réelle, modèles simulés et index en mémoire pour les tests courants."""

import asyncio
import threading
from copy import deepcopy

import pymupdf
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode
from PIL import Image

from maintidoc import config
from maintidoc.ingestion import pdf_parser, pipeline
from maintidoc.mcp import tools
from maintidoc.retrieval import rag, retriever
from maintidoc.retrieval.retriever import figures_des_pages, rechercher_passages
from maintidoc.security.roles import droits_lisibles

TECHNICIEN = droits_lisibles("technicien")


@pytest.fixture
def documents_test(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "images").mkdir()
    photo = tmp_path / "images" / "photo_test.png"
    Image.new("RGB", (32, 32), "red").save(photo)
    manuel = tmp_path / "documents" / "manuel_test.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 40), "Le bac a papier est vide. Ajouter du papier.")
        page.insert_image(pymupdf.Rect(40, 80, 140, 180), filename=str(photo))
        for x in [40, 160, 400]:
            page.draw_line((x, 240), (x, 320))
        for y in [240, 280, 320]:
            page.draw_line((40, y), (400, y))
        for x, y, texte in [
            (50, 260, "Code"),
            (170, 260, "Action"),
            (50, 300, "E02"),
            (170, 300, "Ajouter du papier"),
        ]:
            page.insert_text((x, y), texte)
        pdf.save(manuel)
    return manuel, photo


@pytest.fixture
def bases(monkeypatch, tmp_path):
    etat = {}
    pixels = []

    class IndexMemoire:
        def __init__(self):
            self.noeuds = []

        def ajouter(self, noeuds):
            self.noeuds.extend(deepcopy(noeuds))

        def supprimer(self, version):
            self.noeuds = [n for n in self.noeuds if n.metadata["version"] != version]

        def documents(self, version=None, criteres=None, droits=None):
            version = version or etat.get("version")
            return [
                Document(page_content=n.get_content(), metadata=n.metadata)
                for n in self.noeuds
                if n.metadata["version"] == version
                and all(n.metadata.get(k) == v for k, v in (criteres or {}).items())
                and (droits is None or n.metadata.get("droits_acces") in droits)
            ]

        def proches(self, vecteur, nombre=6, sources=None, droits=None):
            return [
                d
                for d in self.documents(droits=droits)
                if not sources or d.metadata["source"] in sources
            ][:nombre]

    textes, images = IndexMemoire(), IndexMemoire()

    def publier(version, compteurs):
        etat.clear()
        etat.update(version=version, **compteurs)

    def encoder(chemins):
        for chemin in chemins:
            with Image.open(chemin) as image:
                pixels.append(image.getpixel((0, 0)))
        return [[1.0, 0.0, 0.0] for _ in chemins]

    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(pipeline, "preparer_stockage", lambda: None)
    monkeypatch.setattr(pipeline, "publier_index", publier)
    monkeypatch.setattr(pipeline, "embeddings", lambda: MockEmbedding(embed_dim=16))
    monkeypatch.setattr(retriever, "embeddings", lambda: MockEmbedding(embed_dim=16))
    monkeypatch.setattr(
        pipeline, "decrire_image", lambda chemin: "Carré rouge visible dans la figure."
    )
    textes_clip = []

    def encoder_textes(questions):
        textes_clip.extend(questions)
        return [[1.0, 0.0, 0.0] for _ in questions]

    monkeypatch.setattr(rag, "encoder_textes", encoder_textes)
    photos_decrites = []

    def decrire_photo(chemin):
        photos_decrites.append(chemin.name)
        return "Pompe bleue, garniture visible."

    monkeypatch.setattr(rag, "decrire_image", decrire_photo)
    for module in [pipeline, rag]:
        monkeypatch.setattr(module, "base_documentaire", lambda: textes)
        monkeypatch.setattr(module, "base_figures", lambda: images)
        monkeypatch.setattr(module, "etat_index", lambda: etat or None)
        monkeypatch.setattr(module, "encoder_images", encoder)
    images.textes_clip = textes_clip
    images.photos_decrites = photos_decrites
    return textes, images, etat, pixels


def noeud(texte, page=1, source="manuel.pdf", type="texte", **metadata):
    return TextNode(
        text=texte,
        embedding=[0.5] * 16,
        metadata={
            "source": source,
            "page": page,
            "type": type,
            "version": "ancienne",
            "droits_acces": "technicien",
            **metadata,
        },
    )


def test_extraction_llamaindex_texte_image_et_tableau(bases, documents_test):
    manuel, _ = documents_test
    documents = pdf_parser.extraire_pdf(manuel)
    assert {n.metadata["type"] for n in documents} == {"texte", "figure", "tableau"}
    assert all(
        n.metadata["source"] == manuel.name and n.metadata["page"] == 1
        for n in documents
    )
    tableau = next(n for n in documents if n.metadata["type"] == "tableau")
    assert tableau.metadata["lignes"] == [
        ["Code", "Action"],
        ["E02", "Ajouter du papier"],
    ]
    assert "| E02 | Ajouter du papier |" in tableau.text
    figure = next(n for n in documents if n.metadata["type"] == "figure")
    assert (config.DATA / figure.metadata["image"]).is_file()


def test_extraction_ignore_un_bloc_image_vide(bases, documents_test, monkeypatch):
    manuel, _ = documents_test
    get_text_original = pymupdf.Page.get_text

    def get_text_avec_image_vide(page, option="text", *args, **kwargs):
        resultat = get_text_original(page, option, *args, **kwargs)
        if option == "dict":
            resultat["blocks"].append({"type": 1, "bbox": (0, 0, 0, 0), "image": b""})
        return resultat

    monkeypatch.setattr(pymupdf.Page, "get_text", get_text_avec_image_vide)
    documents = pdf_parser.extraire_pdf(manuel)
    assert sum(n.metadata["type"] == "figure" for n in documents) == 1
    assert any(n.metadata["type"] == "texte" for n in documents)


def test_ingestion_indexe_les_descriptions_et_les_pixels(bases, documents_test):
    textes, images, etat, pixels = bases
    resultat = pipeline.main()
    assert resultat["tableaux"] == 1 and resultat["figures"] == 1
    assert pixels == [(255, 0, 0)]
    descriptions = [d for d in textes.documents() if d.metadata["type"] == "figure"]
    assert "Carré rouge" in descriptions[0].page_content
    assert (
        images.documents()[0].metadata["description"]
        == "Carré rouge visible dans la figure."
    )
    assert images.documents()[0].metadata["version"] == etat["version"]


def test_dessin_vectoriel_converti_en_figure_indexable(bases, tmp_path):
    manuel = tmp_path / "schema.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 40), "Schema de la machine")
        page.draw_circle((200, 200), 80, color=(1, 0, 0), fill=(1, 0, 0))
        pdf.save(manuel)
    figures = [
        n for n in pdf_parser.extraire_pdf(manuel) if n.metadata["type"] == "figure"
    ]
    assert len(figures) == 1
    assert figures[0].metadata["origine"] == "dessin_vectoriel"
    assert (tmp_path / figures[0].metadata["image"]).is_file()


def test_rag_recherche_texte_descriptions_et_sources(bases, monkeypatch):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("E02 : ajouter du papier.", page=4)])
    images.ajouter(
        [
            noeud(
                "Voyant papier rouge.",
                page=4,
                type="figure",
                image="figures/voyant.png",
            )
        ]
    )
    monkeypatch.setattr(rag, "modele", lambda: None)

    def agent_simule(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": "E02 papier"})
                assert (
                    "ajouter du papier" in contenu and "figures/voyant.png" in contenu
                )
                return {
                    "messages": [
                        ToolMessage(content=contenu, tool_call_id="test"),
                        AIMessage(content="Ajouter du papier [manuel.pdf, page 4]."),
                    ]
                }

        return Agent()

    monkeypatch.setattr(rag, "create_agent", agent_simule)
    resultat = asyncio.run(
        rag.repondre_documentation("Que signifie E02 ?", droits=TECHNICIEN)
    )
    assert {s["type"] for s in resultat["sources"]} == {"texte", "figure"}
    assert "page 4" in resultat["reponse"]


def test_base_vide_ne_genere_pas_de_reponse(bases):
    resultat = asyncio.run(
        rag.repondre_documentation("Question sans source", droits=TECHNICIEN)
    )
    assert resultat["sources"] == [] and "vide" in resultat["reponse"]


def test_question_generale_recherche_meme_si_le_modele_oublie_outil(bases, monkeypatch):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Guide utilisateur Epson ET-2850.", page=11)])
    monkeypatch.setattr(rag, "modele", lambda: None)
    appels = []

    class Agent:
        async def ainvoke(self, etat, **kwargs):
            appels.append(etat)
            if len(appels) == 1:
                return {"messages": [AIMessage(content="Précisez votre appareil.")]}
            messages = etat["messages"]
            assert messages[1].tool_calls[0]["name"] == "rechercher_manuels"
            assert isinstance(messages[2], ToolMessage)
            assert "Guide utilisateur Epson ET-2850" in messages[2].text
            return {
                "messages": [
                    *messages,
                    AIMessage(content="Le PDF est le guide Epson ET-2850, page 11."),
                ]
            }

    monkeypatch.setattr(rag, "create_agent", lambda **kwargs: Agent())
    resultat = asyncio.run(
        rag.repondre_documentation("c quoi le pdf", droits=TECHNICIEN)
    )
    assert len(appels) == 2
    assert "guide Epson" in resultat["reponse"]
    assert resultat["sources"][0]["page"] == 11


def test_recherche_procedure_pages_de_suite_et_bon_modele(bases, monkeypatch):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    source = "epson_et2850_guide_fr.pdf"
    donnees = [
        (
            8,
            "Bourrages papier................224\nBourrages arrière................227",
        ),
        (59, "Types de papier Epson compatibles."),
        (224, "Bourrage papier : retirez le papier coincé."),
        (225, "Ouvrez le scanner à deux mains."),
        (226, "Ne touchez pas au câble plat blanc."),
        (227, "Bourrage papier dans le capot arrière."),
    ]
    textes.ajouter(
        [noeud(t, page=p, source=source) for p, t in donnees]
        + [noeud("Bourrage papier", source="epson_et4750.pdf")]
    )
    monkeypatch.setattr(
        textes, "proches", lambda *args, **kwargs: textes.documents()[:1]
    )
    resultat = rechercher_passages(
        textes,
        "Comment retirer un bourrage papier sur mon Epson ET-2850 ?",
        "Papier Epson ET-4750",
    )
    assert {224, 225, 226}.issubset({d.metadata["page"] for d in resultat})
    assert all(d.metadata["source"] == source for d in resultat)
    assert 8 not in {d.metadata["page"] for d in resultat}
    assert len(resultat) <= 6


@pytest.mark.parametrize(
    "question, famille",
    [
        ("Comment fonctionne l'imprimante ?", "imprimante"),
        ("Mon imprimante ne marche pas", "imprimante"),
        ("La pompe Wilo ne marche pas", "pompe"),
    ],
)
def test_famille_citee_limite_la_recherche_a_ses_manuels(bases, question, famille):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter(
        [
            noeud(
                "Mode de fonctionnement normal : la pompe fonctionne. "
                "Mise en marche, marche à sec interdite.",
                page=p,
                source="wilo.pdf",
                famille="pompe",
            )
            for p in (76, 77, 78)
        ]
        # Les manuels Epson disent « produit » plutôt que « imprimante ».
        + [
            noeud(
                "Notions de base concernant le produit : le produit ne marche pas, "
                "il fonctionne après avoir appuyé sur la touche d'alimentation.",
                page=12,
                source="epson.pdf",
                famille="imprimante",
            ),
            # Un guide de sécurité générale parle aussi de fonctionnement et de marche.
            noeud(
                "Mode de fonctionnement maintenance : empêcher toute mise en marche.",
                page=5,
                source="inrs.pdf",
                famille="transverse",
            ),
        ]
    )
    resultat = rechercher_passages(textes, question, question, TECHNICIEN)
    assert resultat
    familles = {
        "wilo.pdf": "pompe",
        "epson.pdf": "imprimante",
        "inrs.pdf": "transverse",
    }
    assert {familles[d.metadata["source"]] for d in resultat} == {famille}


def test_recherche_descriptions_et_tableaux_interrogeables(bases):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter(
        [
            noeud(
                "Capture montrant un voyant triangulaire rouge.", page=12, type="figure"
            ),
            noeud(
                "Tableau 1 : E02 | Ajouter du papier",
                page=4,
                type="tableau",
                lignes=[["E02", "Ajouter du papier"]],
            ),
        ]
    )
    assert (
        rechercher_passages(textes, "voyant triangulaire rouge")[0].metadata["page"]
        == 12
    )
    assert (
        "Ajouter du papier" in rechercher_passages(textes, "Code E02")[0].page_content
    )


def test_page_commencant_par_etape_quatre_conserve_la_precedente(bases):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter(
        [
            noeud("14\n1. Ouvrez le capot.", page=14),
            noeud("15\n4. Retirez le papier coincé.", page=15),
        ]
    )
    assert [
        d.metadata["page"]
        for d in rechercher_passages(textes, "Retirer le papier coincé")[:2]
    ] == [14, 15]


def test_illustrations_appartiennent_aux_pages_retrouvees(bases):
    _, images, etat, _ = bases
    etat["version"] = "ancienne"
    images.ajouter(
        [
            noeud("Figure", page=p, type="figure", image=f"figures/{p}.png")
            for p in [93, 224, 225]
        ]
    )
    documents = [
        Document(page_content="Procédure", metadata={"source": "manuel.pdf", "page": p})
        for p in [224, 225, 226]
    ]
    assert [d.metadata["page"] for d in figures_des_pages(images, documents)] == [
        224,
        225,
    ]


def test_figure_principale_preferee_aux_icones(bases):
    _, images, etat, _ = bases
    etat["version"] = "ancienne"
    images.ajouter(
        [
            noeud("Icône", type="figure", image="icone.png", bbox=[0, 0, 14, 14]),
            noeud(
                "Petite capture",
                type="figure",
                image="petite.png",
                bbox=[0, 0, 100, 80],
            ),
            noeud(
                "Capture principale",
                type="figure",
                image="principale.png",
                bbox=[0, 0, 300, 200],
            ),
        ]
    )
    document = Document(
        page_content="Procédure", metadata={"source": "manuel.pdf", "page": 1}
    )
    assert (
        figures_des_pages(images, [document])[0].metadata["image"] == "principale.png"
    )
    images.noeuds = images.noeuds[:1]
    assert figures_des_pages(images, [document]) == []


@pytest.mark.parametrize("echec", ["", "texte", "figure", "description"])
def test_lots_et_version_active_preservee_en_cas_echec(
    bases, documents_test, monkeypatch, echec
):
    textes, images, etat, _ = bases
    _, photo = documents_test
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Ancien manuel")])
    images.ajouter([noeud("Ancienne figure", type="figure")])
    donnees = [noeud(f"Passage {i}") for i in range(33)] + [
        noeud("Figure", type="figure", image=f"images/{photo.name}") for _ in range(9)
    ]
    monkeypatch.setattr(pipeline, "extraire_pdf", lambda pdf: donnees)
    lots_textes, lots_figures, descriptions = [], [], []

    class EmbeddingsMesures(MockEmbedding):
        def get_text_embedding_batch(self, text_list, **kwargs):
            lots_textes.append(len(text_list))
            if echec == "texte" and len(lots_textes) == 2:
                raise ConnectionError("Ollama indisponible")
            return super().get_text_embedding_batch(text_list, **kwargs)

    def encoder(chemins):
        lots_figures.append(len(chemins))
        if echec == "figure" and len(lots_figures) == 2:
            raise RuntimeError("CLIP indisponible")
        return [[1.0, 0.0, 0.0] for _ in chemins]

    def decrire(chemin):
        descriptions.append(chemin)
        if echec == "description" and len(descriptions) == 2:
            raise RuntimeError("Vision indisponible")
        return "Carré rouge"

    monkeypatch.setattr(pipeline, "embeddings", lambda: EmbeddingsMesures(embed_dim=16))
    monkeypatch.setattr(pipeline, "encoder_images", encoder)
    monkeypatch.setattr(pipeline, "decrire_image", decrire)
    if echec:
        with pytest.raises(RuntimeError, match="précédent reste actif"):
            pipeline.main()
        assert etat["version"] == "ancienne"
        assert [d.page_content for d in textes.documents()] == ["Ancien manuel"]
        assert [d.page_content for d in images.documents()] == ["Ancienne figure"]
    else:
        assert pipeline.main() == {"passages": 33, "tableaux": 0, "figures": 9}
        assert len(textes.documents()) == 42  # Passages et descriptions visuelles.
        assert len(images.documents()) == 9
        assert not textes.documents(version="ancienne")
        assert lots_textes == [16, 16, 10] and lots_figures == [4, 4, 1]


def test_mcp_conserve_les_references_sans_llm(monkeypatch):
    async def resultat_rag(question, photo_reference, droits):
        assert droits == TECHNICIEN
        return {
            "reponse": "Ajouter du papier.",
            "sources": [
                {
                    "source": "manuel.pdf",
                    "page": 4,
                    "type": "figure",
                    "image": "figures/voyant.png",
                }
            ],
        }

    monkeypatch.setattr(tools, "repondre_documentation", resultat_rag)
    texte = asyncio.run(tools.rag_multimodal("E02 ?", droits=TECHNICIEN))
    assert texte.startswith("Ajouter du papier.")
    assert "manuel.pdf, page 4, figure : figures/voyant.png" in texte


@pytest.mark.parametrize("deconnexion", [False, True])
def test_mcp_partage_indexation_et_attend_avant_recherche(monkeypatch, deconnexion):
    terminer = threading.Event()
    appels = []

    async def executer():
        debut = asyncio.Event()
        boucle = asyncio.get_running_loop()

        def reconstruire():
            appels.append("indexation")
            boucle.call_soon_threadsafe(debut.set)
            if not terminer.wait(timeout=5):
                raise RuntimeError("Le test n'a pas libéré l'indexation")
            appels.append("fin indexation")
            return {"passages": 3, "figures": 1, "tableaux": 1}

        async def rechercher(question, photo_reference, droits):
            appels.append("recherche")
            return {"reponse": "Prêt", "sources": []}

        monkeypatch.setattr(tools, "verrou_index", asyncio.Lock())
        monkeypatch.setattr(tools, "tache_indexation", None)
        monkeypatch.setattr(tools, "reconstruire_index", reconstruire)
        monkeypatch.setattr(tools, "repondre_documentation", rechercher)
        indexation = asyncio.create_task(tools.indexer_manuels())
        try:
            await asyncio.wait_for(debut.wait(), timeout=5)
            doublon = asyncio.create_task(tools.indexer_manuels())
            await asyncio.sleep(0)
            assert not doublon.done()
            if deconnexion:
                indexation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await indexation
                assert tools.verrou_index.locked()
            recherche = asyncio.create_task(
                tools.rag_multimodal("Question", droits=TECHNICIEN)
            )
            await asyncio.sleep(0)
            assert appels == ["indexation"]
            terminer.set()
            resultat = await doublon
            assert "1 tableaux" in resultat
            if not deconnexion:
                assert await indexation == resultat
            assert await recherche == "Prêt"
        finally:
            terminer.set()

    asyncio.run(executer())
    assert appels == ["indexation", "fin indexation", "recherche"]


def test_indexation_attend_la_recherche_en_cours(monkeypatch):
    async def executer():
        terminer = asyncio.Event()
        debut = asyncio.Event()
        appels = []

        async def rechercher(question, photo_reference, droits):
            debut.set()
            await terminer.wait()
            appels.append("recherche terminée")
            return {"reponse": "Prêt", "sources": []}

        def reconstruire():
            appels.append("indexation")
            return {"passages": 3, "tableaux": 1, "figures": 1}

        monkeypatch.setattr(tools, "verrou_index", asyncio.Lock())
        monkeypatch.setattr(tools, "tache_indexation", None)
        monkeypatch.setattr(tools, "repondre_documentation", rechercher)
        monkeypatch.setattr(tools, "reconstruire_index", reconstruire)
        recherche = asyncio.create_task(
            tools.rag_multimodal("Question", droits=TECHNICIEN)
        )
        await asyncio.wait_for(debut.wait(), timeout=5)
        indexation = asyncio.create_task(tools.indexer_manuels())
        try:
            await asyncio.sleep(0)
            assert not indexation.done() and not appels
        finally:
            terminer.set()
        await asyncio.wait_for(recherche, timeout=5)
        assert "terminée" in await asyncio.wait_for(indexation, timeout=5)
        assert appels == ["recherche terminée", "indexation"]

    asyncio.run(executer())


def test_indexation_peut_reessayer_apres_echec(monkeypatch):
    appels = []

    def reconstruire():
        appels.append("indexation")
        if len(appels) == 1:
            raise RuntimeError("Vision indisponible")
        return {"passages": 3, "tableaux": 1, "figures": 1}

    async def executer():
        monkeypatch.setattr(tools, "verrou_index", asyncio.Lock())
        monkeypatch.setattr(tools, "tache_indexation", None)
        monkeypatch.setattr(tools, "reconstruire_index", reconstruire)
        with pytest.raises(RuntimeError, match="Vision indisponible"):
            await tools.indexer_manuels()
        assert not tools.verrou_index.locked()
        assert "terminée" in await tools.indexer_manuels()

    asyncio.run(executer())
    assert len(appels) == 2


def test_ingestion_copie_les_metadonnees_du_manifeste(bases, documents_test):
    textes, images, etat, _ = bases
    (config.DATA / "documents" / "manifest.csv").write_text(
        "doc_id,titre,fabricant,modele,famille,equipment_id,langue,version,"
        "droits_acces,url_source,date_telechargement,licence\n"
        "manuel_test,Manuel,F,M,imprimante,IMP-CASA-01,fr,v3,chef_equipe,,,\n",
        encoding="utf-8",
    )
    pipeline.main()
    elements = textes.documents() + images.documents()
    assert {d.metadata["type"] for d in elements} == {"texte", "tableau", "figure"}
    for document in elements:
        assert {
            cle: document.metadata[cle]
            for cle in ("famille", "equipment_id", "version_document", "droits_acces")
        } == {
            "famille": "imprimante",
            "equipment_id": "IMP-CASA-01",
            "version_document": "v3",
            "droits_acces": "chef_equipe",
        }
        assert document.metadata["version"] == etat["version"]


@pytest.mark.parametrize(
    "role, visible", [("technicien", False), ("chef_equipe", True), ("admin", True)]
)
@pytest.mark.parametrize("avec_photo", [False, True])
def test_document_reserve_au_chef_equipe_invisible_pour_un_technicien(
    bases, monkeypatch, tmp_path, role, visible, avec_photo
):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    reserve = {"source": "fiche_interne_p101.pdf", "droits_acces": "chef_equipe"}
    textes.ajouter(
        [
            noeud("Consignation pompe : procédure interne secrète.", **reserve),
            noeud("Consignation pompe : couper et verrouiller.", source="inrs.pdf"),
        ]
    )
    images.ajouter(
        [
            noeud(
                "Schéma interne.", type="figure", image="figures/interne.png", **reserve
            )
        ]
    )
    photo = ""
    if avec_photo:
        (tmp_path / "images").mkdir(exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(tmp_path / "images" / "photo.png")
        photo = "photo"
    monkeypatch.setattr(rag, "modele", lambda: None)

    def agent_simule(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": "consignation pompe"})
                return {
                    "messages": [
                        ToolMessage(content=contenu, tool_call_id="test"),
                        AIMessage(content=contenu),
                    ]
                }

        return Agent()

    monkeypatch.setattr(rag, "create_agent", agent_simule)
    resultat = asyncio.run(
        rag.repondre_documentation(
            "Comment consigner la pompe ?", photo, droits=droits_lisibles(role)
        )
    )
    sources = {s["source"] for s in resultat["sources"]}
    assert "inrs.pdf" in sources
    assert ("fiche_interne_p101.pdf" in sources) == visible
    assert ("secrète" in resultat["reponse"]) == visible
    if avec_photo:
        assert ("figures/interne.png" in resultat["reponse"]) == visible


def test_sans_figure_sur_les_pages_recherche_texte_image_dans_le_meme_manuel(
    bases, monkeypatch
):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter(
        [noeud("Remplacement de la garniture mécanique.", page=12, source="ksb.pdf")]
    )
    images.ajouter(
        [
            noeud(
                "Autre manuel.", page=2, source="wilo.pdf", type="figure", image="w.png"
            ),
            noeud(
                "Réservée.",
                page=31,
                source="ksb.pdf",
                type="figure",
                image="interne.png",
                droits_acces="chef_equipe",
            ),
            noeud(
                "Pictogramme.",
                page=3,
                source="ksb.pdf",
                type="figure",
                image="icone.png",
                bbox=[0, 0, 12, 12],
            ),
            noeud(
                "Coupe.", page=30, source="ksb.pdf", type="figure", image="coupe.png"
            ),
        ]
    )
    monkeypatch.setattr(rag, "modele", lambda: None)

    def agent_simule(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": "garniture"})
                return {"messages": [ToolMessage(content=contenu, tool_call_id="t")]}

        return Agent()

    monkeypatch.setattr(rag, "create_agent", agent_simule)
    question = "Comment remplacer la garniture ?"
    resultat = asyncio.run(rag.repondre_documentation(question, droits=TECHNICIEN))
    assert images.textes_clip == [question]
    figures = [s["image"] for s in resultat["sources"] if s["type"] == "figure"]
    assert figures == ["coupe.png"]


def test_figure_sur_la_page_pas_de_recherche_texte_image(bases, monkeypatch):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique.", page=12, source="ksb.pdf")])
    images.ajouter(
        [noeud("Coupe.", page=12, source="ksb.pdf", type="figure", image="p12.png")]
    )
    monkeypatch.setattr(rag, "modele", lambda: None)

    def agent_simule(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": "garniture"})
                return {"messages": [ToolMessage(content=contenu, tool_call_id="t")]}

        return Agent()

    monkeypatch.setattr(rag, "create_agent", agent_simule)
    resultat = asyncio.run(rag.repondre_documentation("Garniture ?", droits=TECHNICIEN))
    assert images.textes_clip == []
    assert [s["image"] for s in resultat["sources"] if s["type"] == "figure"] == [
        "p12.png"
    ]


def test_extraction_developpe_les_ligatures(bases, tmp_path):
    manuel = tmp_path / "ligatures.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        ecrivain = pymupdf.TextWriter(page.rect)
        ecrivain.append(
            (40, 60),
            "La \ufb01che de con\ufb01guration du \ufb02otteur est e\ufb03cace.",
            pymupdf.Font("helv"),
            11,
        )
        ecrivain.write_text(page)
        pdf.save(manuel)
    (texte,) = pdf_parser.extraire_pdf(manuel)
    assert "fiche de configuration du flotteur est efficace" in texte.text


def pages_garniture(textes, etat):
    etat["version"] = "ancienne"
    textes.ajouter(
        [
            noeud("Garniture mécanique : description générale du joint.", page=5),
            noeud("Garniture mécanique garniture : liste des pièces.", page=20),
            noeud("Remplacer la garniture : déposer le moteur, puis la roue.", page=40),
        ]
    )


def test_sans_reglage_ni_rrf_ni_reranker(bases, monkeypatch):
    textes, _, etat, _ = bases
    pages_garniture(textes, etat)
    # Réglages par défaut, quel que soit le .env local.
    monkeypatch.setattr(config, "RECHERCHE_RRF", False)
    monkeypatch.setattr(config, "RECHERCHE_RERANKER", False)

    def interdit(*args):
        raise AssertionError("reranker appelé sans réglage")

    monkeypatch.setattr(retriever, "noter", interdit)
    assert rechercher_passages(textes, "Comment remplacer la garniture ?")


def test_rrf_puis_reranker_choisissent_les_pages_d_ancrage(bases, monkeypatch):
    textes, _, etat, _ = bases
    pages_garniture(textes, etat)
    monkeypatch.setattr(config, "RECHERCHE_RRF", True)
    monkeypatch.setattr(config, "RECHERCHE_RERANKER", True)
    notes = []

    def noter(question, passages):
        notes.append(len(passages))
        return [0.9 if "déposer le moteur" in p else 0.1 for p in passages]

    monkeypatch.setattr(retriever, "noter", noter)
    resultat = rechercher_passages(textes, "Comment remplacer la garniture ?")
    # Le reranker place la procédure en tête, même si BM25 préférait la page 20.
    assert resultat[0].metadata["page"] == 40
    assert notes == [3]


def test_rrf_seule_fusionne_lexical_et_semantique(bases, monkeypatch):
    textes, _, etat, _ = bases
    pages_garniture(textes, etat)
    monkeypatch.setattr(config, "RECHERCHE_RRF", True)
    monkeypatch.setattr(config, "RECHERCHE_RERANKER", False)
    page_40 = next(d for d in textes.documents() if d.metadata["page"] == 40)
    nombres = []

    def proches(vecteur, nombre=6, sources=None, droits=None):
        nombres.append(nombre)
        return [page_40]

    monkeypatch.setattr(textes, "proches", proches)
    resultat = rechercher_passages(textes, "garniture garniture")
    assert nombres == [retriever.NOMBRE_CANDIDATS]
    # Seule la page 40 est classée par les deux recherches : RRF la met en tête.
    assert resultat[0].metadata["page"] == 40


def agent_qui_repond(texte, requete="garniture"):
    def creer(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": requete})
                return {
                    "messages": [
                        ToolMessage(content=contenu, tool_call_id="t"),
                        AIMessage(content=texte),
                    ]
                }

        return Agent()

    return creer


def test_sans_passage_clarification_au_lieu_d_une_reponse_inventee(bases, monkeypatch):
    _, _, etat, _ = bases
    etat["version"] = "ancienne"
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_repond("Serrez à 40 Nm."))
    resultat = asyncio.run(rag.repondre_documentation("Couple ?", droits=TECHNICIEN))
    assert resultat == {
        "reponse": rag.SANS_PASSAGE,
        "sources": [],
        "incertitude": rag.INCERTITUDE_SANS_PASSAGE,
        "clarification": rag.CLARIFICATION_CONTEXTE,
    }


def test_sans_passage_repond_en_anglais_a_une_question_en_anglais(bases, monkeypatch):
    _, _, etat, _ = bases
    etat["version"] = "ancienne"
    monkeypatch.setattr(rag, "modele", lambda: None)
    contenus = []
    monkeypatch.setattr(rag, "create_agent", agent_qui_note(contenus))
    resultat = asyncio.run(
        rag.repondre_documentation("What is the tightening torque?", droits=TECHNICIEN)
    )
    assert "en anglais pour une question en anglais" in contenus[0]
    assert resultat["sources"] == []
    assert resultat["reponse"].startswith("I found no relevant passage")
    assert resultat["clarification"].startswith("What is the exact model")


def test_reserves_du_modele_separees_de_la_reponse(bases, monkeypatch):
    textes, _, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique : remplacement.", page=4)])
    monkeypatch.setattr(rag, "modele", lambda: None)
    reponse = (
        "Remplacez la garniture (manuel.pdf, page 4).\n"
        "Incertitude : le couple de serrage n'est pas indiqué.\n"
        "Clarification : Quel est le modèle exact de la pompe ?"
    )
    monkeypatch.setattr(rag, "create_agent", agent_qui_repond(reponse))
    resultat = asyncio.run(rag.repondre_documentation("Garniture ?", droits=TECHNICIEN))
    assert resultat["reponse"] == "Remplacez la garniture (manuel.pdf, page 4)."
    assert resultat["incertitude"] == "le couple de serrage n'est pas indiqué."
    assert resultat["clarification"] == "Quel est le modèle exact de la pompe ?"


@pytest.mark.parametrize(
    "scores, attendu",
    [
        ((0.91, 0.90), "ksb.pdf"),
        ((0.40, 0.30), "plaque signalétique"),
        ((0.95, 0.70), None),
    ],
)
def test_photo_ambigue_ou_peu_ressemblante(
    bases, monkeypatch, tmp_path, scores, attendu
):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique.", page=4)])
    (tmp_path / "images").mkdir(exist_ok=True)
    Image.new("RGB", (8, 8), "blue").save(tmp_path / "images" / "photo.png")
    trouvees = [
        Document(
            page_content="Coupe.",
            metadata={
                "source": source,
                "page": 3,
                "type": "figure",
                "image": f"{source}.png",
                "score": score,
            },
        )
        for source, score in zip(("ksb.pdf", "wilo.pdf"), scores)
    ]
    monkeypatch.setattr(images, "proches", lambda *args, **kwargs: trouvees)
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_repond("Réponse."))
    resultat = asyncio.run(
        rag.repondre_documentation("Quelle pièce ?", "photo", droits=TECHNICIEN)
    )
    if attendu is None:
        assert resultat["clarification"] is None
    else:
        assert attendu in resultat["clarification"]
        assert resultat["incertitude"]


def test_photo_sans_figure_ressemblante_n_apporte_pas_ces_figures(
    bases, monkeypatch, tmp_path
):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Minuterie d'extinction : Paramètres.", page=20)])
    photo_de_test(tmp_path)
    # Scores CLIP observés pour la photo d'une page de texte d'un manuel Epson face
    # aux tableaux des manuels de pompes : du bruit, pas une ressemblance.
    trouvees = [
        Document(
            page_content="Tableau des pannes d'une pompe (marque Wilo visible).",
            metadata={
                "source": "wilo.pdf",
                "page": 20,
                "type": "figure",
                "image": "wilo.png",
                "score": score,
            },
        )
        for score in (0.64, 0.63)
    ]

    def proches(vecteur, nombre=6, sources=None, droits=None):
        # Comme l'index réel, le filtre sources écarte les autres manuels.
        return [f for f in trouvees if not sources or f.metadata["source"] in sources]

    monkeypatch.setattr(images, "proches", proches)
    contenus = []
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_note(contenus))
    resultat = asyncio.run(
        rag.repondre_documentation(
            "Cette photo parle de quoi ?", "photo", droits=TECHNICIEN
        )
    )
    _, contenu = contenus
    # Une figure qui ne ressemble pas à la photo n'est pas un indice pour le modèle.
    assert "Wilo" not in contenu
    assert all(source["source"] != "wilo.pdf" for source in resultat["sources"])
    assert "plaque signalétique" in resultat["clarification"]


def test_mcp_transmet_incertitude_et_clarification(monkeypatch):
    async def resultat_rag(question, photo_reference, droits):
        return {
            "reponse": "Remplacez la garniture.",
            "sources": [{"source": "ksb.pdf", "page": 4, "type": "texte"}],
            "incertitude": "Couple non indiqué.",
            "clarification": "Quel modèle ?",
        }

    monkeypatch.setattr(tools, "repondre_documentation", resultat_rag)
    texte = asyncio.run(tools.rag_multimodal("Garniture ?", droits=TECHNICIEN))
    assert texte == (
        "Remplacez la garniture.\n\nIncertitude : Couple non indiqué.\n\n"
        "Clarification : Quel modèle ?\n\nSources consultées :\n- ksb.pdf, page 4"
    )


def photo_de_test(tmp_path, nom="photo.png"):
    (tmp_path / "images").mkdir(exist_ok=True)
    Image.new("RGB", (8, 8), "blue").save(tmp_path / "images" / nom)


def agent_qui_note(contenus, texte="Réponse.", requete="pièce"):
    def creer(model, tools, system_prompt):
        contenus.append(system_prompt)

        class Agent:
            async def ainvoke(self, etat, **kwargs):
                contenu = await tools[0].ainvoke({"requete": requete})
                contenus.append(contenu)
                return {
                    "messages": [
                        ToolMessage(content=contenu, tool_call_id="t"),
                        AIMessage(content=texte),
                    ]
                }

        return Agent()

    return creer


def test_photo_decrite_par_le_vlm_et_combinee_a_la_recherche(
    bases, monkeypatch, tmp_path
):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Roulement à billes côté accouplement.", page=9)])
    photo_de_test(tmp_path)
    monkeypatch.setattr(
        rag, "decrire_image", lambda chemin: "Roulement à billes, cage abîmée."
    )
    reformulations, contenus = [], []
    rechercher = rag.rechercher_passages

    def espion(base, question, reformulation="", droits=None):
        reformulations.append(reformulation)
        return rechercher(base, question, reformulation, droits)

    monkeypatch.setattr(rag, "rechercher_passages", espion)
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_note(contenus))
    resultat = asyncio.run(
        rag.repondre_documentation(
            "Quelle pièce est usée ?", "photo", droits=TECHNICIEN
        )
    )
    # La description générée enrichit la requête sans remplacer les mots du technicien.
    assert reformulations == ["pièce Roulement à billes, cage abîmée."]
    prompt, contenu = contenus
    assert "description générée de la photo" in prompt
    assert contenu.startswith(
        f"[{rag.DESCRIPTION_PHOTO}]\nRoulement à billes, cage abîmée."
    )
    assert resultat["description_photo"] == "Roulement à billes, cage abîmée."
    # La description n'est pas une source citée.
    assert all(source["source"] == "manuel.pdf" for source in resultat["sources"])


def test_photo_decrite_une_seule_fois_par_question(bases, monkeypatch, tmp_path):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique.", page=4)])
    photo_de_test(tmp_path)
    contenus = []

    def creer(model, tools, system_prompt):
        class Agent:
            async def ainvoke(self, etat, **kwargs):
                for requete in ("garniture", "joint"):
                    contenus.append(await tools[0].ainvoke({"requete": requete}))
                return {
                    "messages": [
                        ToolMessage(content=contenus[-1], tool_call_id="t"),
                        AIMessage(content="Réponse."),
                    ]
                }

        return Agent()

    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", creer)
    asyncio.run(rag.repondre_documentation("Garniture ?", "photo", droits=TECHNICIEN))
    assert images.photos_decrites == ["photo.png"]
    assert all(c.startswith(f"[{rag.DESCRIPTION_PHOTO}]") for c in contenus)


def test_vlm_indisponible_la_photo_reste_comparee_aux_figures(
    bases, monkeypatch, tmp_path
):
    textes, images, etat, pixels = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique.", page=4)])
    photo_de_test(tmp_path)

    def injoignable(chemin):
        raise ConnectionError("Ollama injoignable")

    monkeypatch.setattr(rag, "decrire_image", injoignable)
    contenus = []
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_note(contenus))
    resultat = asyncio.run(
        rag.repondre_documentation("Garniture ?", "photo", droits=TECHNICIEN)
    )
    assert resultat["reponse"] == "Réponse."
    assert "description_photo" not in resultat
    assert rag.DESCRIPTION_PHOTO not in contenus[-1]
    assert pixels  # CLIP a bien encodé la photo.


def test_sans_photo_aucune_description(bases, monkeypatch):
    textes, images, etat, _ = bases
    etat["version"] = "ancienne"
    textes.ajouter([noeud("Garniture mécanique.", page=4)])
    contenus = []
    monkeypatch.setattr(rag, "modele", lambda: None)
    monkeypatch.setattr(rag, "create_agent", agent_qui_note(contenus))
    resultat = asyncio.run(rag.repondre_documentation("Garniture ?", droits=TECHNICIEN))
    assert images.photos_decrites == []
    assert "description_photo" not in resultat


def test_mcp_affiche_la_description_de_la_photo_avant_les_sources(monkeypatch):
    async def resultat_rag(question, photo_reference, droits):
        return {
            "reponse": "Remplacez le roulement.",
            "sources": [
                {"source": "ksb.pdf", "page": 9, "type": "texte", "image": None}
            ],
            "description_photo": "Roulement à billes, cage abîmée.",
            "incertitude": "Usure à confirmer sur place.",
        }

    monkeypatch.setattr(tools, "repondre_documentation", resultat_rag)
    texte = asyncio.run(tools.rag_multimodal("Pièce ?", "photo", droits=TECHNICIEN))
    assert texte == (
        "Remplacez le roulement.\n\n"
        f"{rag.DESCRIPTION_PHOTO} : Roulement à billes, cage abîmée.\n\n"
        "Incertitude : Usure à confirmer sur place.\n\n"
        "Sources consultées :\n- ksb.pdf, page 9"
    )
