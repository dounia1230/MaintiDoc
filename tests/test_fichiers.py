"""Vérifier les imports et les références d'images sans modèle."""

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from PIL import Image

from maintidoc import config
from maintidoc.ingestion import uploads
from maintidoc.mcp import client
from maintidoc.retrieval.figures import figures_reponse, sources_reponse
from maintidoc.security import jetons


def image_png(taille=(160, 120)):
    image = BytesIO()
    Image.new("RGB", taille).save(image, format="PNG")
    return image.getvalue()


def test_pdf_valide_sans_ecrasement_ni_sortie_du_dossier(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Premier manuel")
        contenu = pdf.tobytes()
        chemin = uploads.enregistrer_fichier("../../manuel.pdf", contenu)
        assert uploads.enregistrer_fichier("manuel.pdf", contenu) == chemin
        pdf[0].insert_text((40, 80), "Nouvelle version")
        autre = uploads.enregistrer_fichier("manuel.pdf", pdf.tobytes())
    assert chemin.parent == tmp_path / "documents"
    assert chemin != autre
    assert chemin.read_bytes() == contenu
    assert len(list(chemin.parent.glob("*.pdf"))) == 2


@pytest.mark.parametrize(
    "nom,contenu",
    [
        ("manuel.pdf", b"invalide"),
        ("photo.png", b"invalide"),
        ("photo.jpg", image_png()),
        ("script.py", b"print(1)"),
        ("vide.pdf", b""),
    ],
)
def test_import_invalide_necrit_rien(tmp_path, monkeypatch, nom, contenu):
    monkeypatch.setattr(config, "DATA", tmp_path)
    with pytest.raises(ValueError):
        uploads.enregistrer_fichier(nom, contenu)
    assert not list(tmp_path.iterdir())


def test_figures_citees_et_pixels_conserves_sans_chemin_externe(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    dossier = tmp_path / "processed" / "figures"
    dossier.mkdir(parents=True)
    (dossier / "voyant.png").write_bytes(image_png())
    (tmp_path / "prive.png").write_bytes(image_png())
    reponse = (
        "Réponse.\n\nSources consultées :\n"
        "- manuel.pdf, page 4, figure : processed/figures/voyant.png\n"
        "- manuel.pdf, page 4, figure : processed/figures/voyant.png\n"
        "- autre.pdf, page 1, figure : processed/figures/../../prive.png\n"
        "- autre.pdf, page 1, figure : processed/figures/absente.png\n"
    )
    figures = figures_reponse(reponse)
    assert len(figures) == 1
    assert (
        figures[0]["legende"]
        == "manuel.pdf, page 4 — figure : processed/figures/voyant.png"
    )
    (dossier / "voyant.png").unlink()
    assert figures[0]["contenu"] == image_png()
    assert figures_reponse("Aucune source") == []


@pytest.mark.parametrize(
    "texte, citee", [("Voir manuel.pdf, page 4.", True), ("Réponse.", False)]
)
def test_figure_marquee_citee_seulement_si_le_texte_cite_sa_page(
    tmp_path, monkeypatch, texte, citee
):
    monkeypatch.setattr(config, "DATA", tmp_path)
    dossier = tmp_path / "processed" / "figures"
    dossier.mkdir(parents=True)
    (dossier / "voyant.png").write_bytes(image_png())
    reponse = (
        f"{texte}\n\nSources consultées :\n"
        "- manuel.pdf, page 4, figure : processed/figures/voyant.png\n"
    )
    # Sans citation, la figure reste proposée (Streamlit), mais non marquée citée.
    (figure,) = figures_reponse(reponse)
    assert figure["citee"] is citee


def test_page_citee_par_le_nom_du_modele_plutot_que_le_fichier(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    dossier = tmp_path / "processed" / "figures"
    dossier.mkdir(parents=True)
    (dossier / "remplissage.png").write_bytes(image_png())
    (dossier / "autre.png").write_bytes(image_png())
    # Réponse observée : le modèle cite « EPSON ET-2830, page 136 », pas le fichier.
    reponse = (
        "Ouvrez le capot des réservoirs [EPSON ET-2830, page 136].\n\n"
        "Sources consultées :\n"
        "- epson-et2830-guide-utilisation-eu.pdf, page 136, figure : "
        "processed/figures/remplissage.png\n"
        "- epson-et4950-guide-utilisateur.pdf, page 198, figure : "
        "processed/figures/autre.png\n"
    )
    figures = figures_reponse(reponse)
    assert [(f["legende"].split(" — ")[0], f["citee"]) for f in figures] == [
        ("epson-et2830-guide-utilisation-eu.pdf, page 136", True)
    ]


def test_apercu_des_pages_citees_conserve_les_dessins_vectoriels(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    dossier = tmp_path / "documents"
    dossier.mkdir()
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=200)
        page.draw_rect(pymupdf.Rect(40, 40, 160, 160), color=(1, 0, 0), fill=(1, 0, 0))
        pdf.new_page(width=200, height=200)
        pdf.save(dossier / "manuel.pdf")
    reponse = (
        "Procédure.\n\nSources consultées :\n"
        "- manuel.pdf, page 1\n- manuel.pdf, page 1\n- manuel.pdf, page 2"
    )
    apercus = figures_reponse(reponse)
    assert len(apercus) == 2
    assert apercus[0]["legende"] == "manuel.pdf, page 1 — aperçu du manuel"
    # Un aperçu de page entière n'est pas une illustration citée.
    assert not any(apercu["citee"] for apercu in apercus)
    with Image.open(BytesIO(apercus[0]["contenu"])) as image:
        assert image.getpixel((image.width // 2, image.height // 2)) == (255, 0, 0)
    (tmp_path / "prive.pdf").write_bytes((dossier / "manuel.pdf").read_bytes())
    assert (
        figures_reponse(
            "\n\nSources consultées :\n- ../prive.pdf, page 1\n- manuel.pdf, page 0\n- manuel.pdf, page 999"
        )
        == []
    )


@pytest.mark.parametrize("page_figure", [1, 2])
@pytest.mark.parametrize("citation", ["Source : manuel.pdf, page 1", "page 1"])
def test_icone_ou_figure_hors_reponse_remplacee_par_page_citee(
    tmp_path, monkeypatch, page_figure, citation
):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "documents").mkdir()
    (tmp_path / "processed" / "figures").mkdir(parents=True)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=200)
        page.draw_rect((40, 40, 160, 160), color=(1, 0, 0), fill=(1, 0, 0))
        pdf.new_page(width=200, height=200)
        pdf.save(tmp_path / "documents" / "manuel.pdf")
    # Même page : icône minuscule. Autre page : vraie figure, mais hors réponse.
    taille = (14, 14) if page_figure == 1 else (360, 260)
    (tmp_path / "processed" / "figures" / "capture.png").write_bytes(image_png(taille))
    resultat = figures_reponse(
        f"Enregistrer le fichier ({citation}).\n\nSources consultées :\n"
        "- manuel.pdf, page 1\n- manuel.pdf, page 2\n"
        f"- manuel.pdf, page {page_figure}, figure : processed/figures/capture.png"
    )
    assert len(resultat) == 1
    assert resultat[0]["legende"] == "manuel.pdf, page 1 — aperçu du manuel"
    with Image.open(BytesIO(resultat[0]["contenu"])) as image:
        assert image.getpixel((image.width // 2, image.height // 2)) == (255, 0, 0)


@pytest.mark.parametrize("erreur", [False, True])
def test_indexation_utilise_mcp_et_remonte_ses_erreurs(monkeypatch, secret, erreur):
    class Session:
        async def call_tool(self, nom, arguments, read_timeout_seconds):
            assert nom == "indexer_manuels"
            assert arguments == {}
            assert read_timeout_seconds.total_seconds() == 1800
            return SimpleNamespace(
                isError=erreur,
                content=[SimpleNamespace(type="text", text="Résultat MCP")],
            )

    class Client:
        def __init__(self, configuration):
            assert configuration["documentation"]["transport"] == "streamable_http"
            assert configuration["documentation"]["sse_read_timeout"] == 1800
            entete = configuration["documentation"]["headers"]["Authorization"]
            charge = jetons.verifier(entete.removeprefix("Bearer "), "identite")
            assert charge["utilisateur"] == "chef.casa"

        @asynccontextmanager
        async def session(self, nom):
            assert nom == "documentation"
            yield Session()

    monkeypatch.setattr(client, "MultiServerMCPClient", Client)
    if erreur:
        with pytest.raises(RuntimeError, match="Résultat MCP"):
            asyncio.run(client.indexer_manuels("chef.casa"))
    else:
        assert asyncio.run(client.indexer_manuels("chef.casa")) == "Résultat MCP"


def test_groupe_erreurs_mcp_deplie_la_cause_sans_perdre_les_details():
    erreur = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [
            ExceptionGroup("groupe interne", [httpx.ReadTimeout("")]),
            ValueError("Détail utile"),
            ValueError("Détail utile"),
        ],
    )
    message = client.message_erreur(erreur)
    assert "délai d'attente" in message
    assert "continuer côté serveur" in message
    assert message.count("Détail utile") == 1
    assert "TaskGroup" not in message


def test_connexion_mcp_refusee_donne_la_commande_de_demarrage():
    assert "uv run maintidoc-mcp" in client.message_erreur(httpx.ConnectError(""))


@pytest.mark.parametrize("expiration", [False, True])
def test_vrai_transport_mcp_et_expiration_de_la_connexion(
    monkeypatch, secret, expiration
):
    # Vrai échange HTTP local ; seul le travail d'indexation est simulé.
    import uvicorn
    from fastapi.testclient import TestClient
    from mcp.server.fastmcp import FastMCP

    from maintidoc.api import main as api_main
    from maintidoc.security.identite import Utilisateur, utilisateur_courant

    mcp = FastMCP("test-indexation", stateless_http=True, json_response=True)

    @mcp.tool()
    async def indexer_manuels() -> str:
        await asyncio.sleep(0.1)
        return "Indexation de test terminée"

    async def executer():
        serveur = uvicorn.Server(
            uvicorn.Config(
                mcp.streamable_http_app(),
                host="127.0.0.1",
                port=0,
                log_level="critical",
            )
        )
        tache = asyncio.create_task(serveur.serve())
        try:
            async with asyncio.timeout(5):
                while not serveur.started:
                    if tache.done():
                        await tache
                    await asyncio.sleep(0.01)
            port = serveur.servers[0].sockets[0].getsockname()[1]
            monkeypatch.setattr(client, "MCP_URL", f"http://127.0.0.1:{port}/mcp")
            if expiration:
                client_mcp = client.MultiServerMCPClient

                def client_court(configuration):
                    configuration["documentation"]["sse_read_timeout"] = 0.02
                    return client_mcp(configuration)

                monkeypatch.setattr(client, "MultiServerMCPClient", client_court)
                with pytest.raises(RuntimeError, match="délai d'attente") as erreur:
                    await client.indexer_manuels("chef.casa")
                assert "TaskGroup" not in str(erreur.value)
            else:
                assert (
                    await client.indexer_manuels("chef.casa")
                    == "Indexation de test terminée"
                )

            def verifier_api():
                # L'indexation est réservée aux chefs d'équipe et administrateurs.
                api_main.app.dependency_overrides[utilisateur_courant] = lambda: (
                    Utilisateur("chef.casa", "chef_equipe", ("CASA",))
                )
                try:
                    reponse = TestClient(api_main.app, base_url=config.API_URL).post(
                        "/index"
                    )
                finally:
                    api_main.app.dependency_overrides.clear()
                if expiration:
                    assert reponse.status_code == 502
                    assert "délai d'attente" in reponse.json()["detail"]
                    assert "TaskGroup" not in reponse.json()["detail"]
                else:
                    assert reponse.json() == {"message": "Indexation de test terminée"}

            # Laisser la boucle HTTP active pendant que l'API utilise son propre thread.
            await asyncio.to_thread(verifier_api)
        finally:
            serveur.should_exit = True
            await asyncio.wait_for(tache, timeout=5)

    asyncio.run(executer())


def test_deux_clients_mcp_attendent_une_seule_indexation(monkeypatch, secret):
    import threading

    import uvicorn
    from mcp.server.fastmcp import FastMCP

    from maintidoc.mcp import tools

    terminer = threading.Event()
    calculs = []

    def reconstruire():
        calculs.append("indexation")
        if not terminer.wait(timeout=10):
            raise RuntimeError("Indexation de test non libérée")
        return {"passages": 3, "tableaux": 1, "figures": 1}

    async def executer():
        clients = []
        deux_clients = asyncio.Event()
        monkeypatch.setattr(tools, "verrou_index", asyncio.Lock())
        monkeypatch.setattr(tools, "tache_indexation", None)
        monkeypatch.setattr(tools, "reconstruire_index", reconstruire)
        mcp = FastMCP("test-concurrence", stateless_http=True, json_response=True)

        @mcp.tool()
        async def indexer_manuels() -> str:
            clients.append("appel")
            if len(clients) == 2:
                deux_clients.set()
            return await tools.indexer_manuels()

        serveur = uvicorn.Server(
            uvicorn.Config(
                mcp.streamable_http_app(),
                host="127.0.0.1",
                port=0,
                log_level="critical",
            )
        )
        tache = asyncio.create_task(serveur.serve())
        try:
            async with asyncio.timeout(5):
                while not serveur.started:
                    if tache.done():
                        await tache
                    await asyncio.sleep(0.01)
            port = serveur.servers[0].sockets[0].getsockname()[1]
            monkeypatch.setattr(client, "MCP_URL", f"http://127.0.0.1:{port}/mcp")
            premier = asyncio.create_task(client.indexer_manuels("chef.casa"))
            second = asyncio.create_task(client.indexer_manuels("admin"))
            await asyncio.wait_for(deux_clients.wait(), timeout=5)
            assert not premier.done() and not second.done()
            terminer.set()
            resultats = await asyncio.wait_for(
                asyncio.gather(premier, second), timeout=5
            )
            assert resultats[0] == resultats[1]
            assert "Indexation terminée" in resultats[0]
            assert calculs == ["indexation"]
        finally:
            terminer.set()
            serveur.should_exit = True
            await asyncio.wait_for(tache, timeout=5)

    asyncio.run(executer())


def test_sources_reponse_lit_le_pied_sans_doublon():
    texte = (
        "R.\n\nSources consultées :\n- a.pdf, page 4\n- a.pdf, page 4\n"
        "- a.pdf, page 5, figure : processed/figures/x.png"
    )
    assert sources_reponse(texte) == [
        {"source": "a.pdf", "page": 4, "figure": None},
        {"source": "a.pdf", "page": 5, "figure": "processed/figures/x.png"},
    ]
    assert sources_reponse("Aucune source") == []


def test_reserves_lues_avant_le_pied_des_sources():
    from maintidoc.retrieval.figures import reserves_reponse

    texte = (
        "Remplacez la garniture.\n\nIncertitude : Couple non indiqué.\n\n"
        "Clarification : Quel modèle ?\n\nSources consultées :\n- ksb.pdf, page 4"
    )
    assert reserves_reponse(texte) == {
        "incertitude": "Couple non indiqué.",
        "clarification": "Quel modèle ?",
    }
    assert reserves_reponse("Réponse simple.") == {
        "incertitude": None,
        "clarification": None,
    }
