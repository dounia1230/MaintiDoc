"""Parcours réel PDF/photo → MCP → LangGraph, activé avec RUN_MODEL_TESTS=1."""

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image, ImageDraw
from qdrant_client import QdrantClient

from aides_mcp import serveur_maintenance
from maintidoc import config
from maintidoc.agents import graph
from maintidoc.agents.graph import construire_graphe
from maintidoc.api import main as api_main
from maintidoc.database import maintenance as base_maintenance
from maintidoc.mcp import client
from maintidoc.security import comptes


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_TESTS") != "1",
    reason="Modèles réels et Qdrant requis : RUN_MODEL_TESTS=1",
)
def test_pdf_photo_bge_qdrant_mcp_langgraph(tmp_path, monkeypatch, secret):
    dossier = tmp_path / "corpus"
    (dossier / "documents").mkdir(parents=True)
    # Le serveur documentaire relit les comptes dans le même dossier de données.
    monkeypatch.setattr(config, "DATA", dossier)
    comptes.creer_comptes_demo()
    (dossier / "images").mkdir()
    photo = dossier / "images" / "voyant.png"
    image = Image.new("RGB", (200, 160), "white")
    dessin = ImageDraw.Draw(image)
    dessin.polygon([(100, 20), (20, 140), (180, 140)], fill="red")
    dessin.text((90, 95), "E02", fill="black")
    image.save(photo)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(
            pymupdf.Rect(40, 40, 520, 160),
            "Manuel de test fictif MAINTiDOC. Equipement DEMO100.\n"
            "Code E02 : le bac a papier est vide. Ajouter du papier dans le bac.\n"
            "La figure represente un voyant triangulaire rouge.",
        )
        page.insert_image(pymupdf.Rect(40, 180, 240, 340), filename=str(photo))
        pdf.save(dossier / "documents" / "manuel_smoke.pdf")
    with socket.socket() as prise:
        prise.bind(("127.0.0.1", 0))
        port = prise.getsockname()[1]
    url = f"http://127.0.0.1:{port}/mcp"
    prefixe = "test_models_" + uuid4().hex
    environnement = {
        **os.environ,
        "QDRANT_PREFIX": prefixe,
        "MCP_URL": url,
        "PYTHONUNBUFFERED": "1",
    }
    demarrage = (
        "import sys; from pathlib import Path; from maintidoc import config; "
        "config.DATA=Path(sys.argv[1]); from maintidoc.mcp import server; "
        "server.mcp.settings.port=int(sys.argv[2]); "
        "server.mcp.run(transport='streamable-http')"
    )
    monkeypatch.setattr(client, "MCP_URL", url)
    journal = tmp_path / "mcp.log"

    async def parcours():
        mcp = MultiServerMCPClient(
            client.configuration("chef.casa", sse_read_timeout=1800)
        )
        async with mcp.session("documentation") as session:
            resultat = await session.call_tool(
                "indexer_manuels", {}, read_timeout_seconds=timedelta(minutes=30)
            )
        assert not resultat.isError, resultat.content
        texte_index = "\n".join(
            bloc.text for bloc in resultat.content if bloc.type == "text"
        )
        print("\nMCP :", texte_index)
        assert "1 figures" in texte_index
        etat = await construire_graphe().ainvoke(
            {
                "question": "Que signifie le code E02 sur le DEMO100 ? Cite le manuel et la page.",
                "photo_reference": "voyant.png",
                "utilisateur": comptes.compte("tech.casa"),
            },
            config={"recursion_limit": 12},
        )
        print("Réponse réelle :", etat["reponse"])
        assert "manuel_smoke.pdf" in etat["reponse"]
        assert "page 1" in etat["reponse"]
        assert "papier" in etat["reponse"].lower()

    with journal.open("w", encoding="utf-8") as sortie:
        serveur = subprocess.Popen(
            [sys.executable, "-c", demarrage, str(dossier), str(port)],
            cwd=Path(__file__).resolve().parents[1],
            env=environnement,
            stdout=sortie,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            limite = time.monotonic() + 60
            with httpx.Client(timeout=1) as http:
                while True:
                    assert serveur.poll() is None, journal.read_text(encoding="utf-8")
                    try:
                        http.get(url)
                        break
                    except httpx.TransportError:
                        if time.monotonic() > limite:
                            pytest.fail(journal.read_text(encoding="utf-8"))
                        time.sleep(0.25)
            asyncio.run(parcours())
        except BaseException:
            print(journal.read_text(encoding="utf-8"))
            raise
        finally:
            if os.name == "nt":
                # Le python.exe du venv peut lancer un processus Python enfant.
                subprocess.run(
                    ["taskkill", "/PID", str(serveur.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                serveur.terminate()
            serveur.wait(timeout=20)
            qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
            try:
                for collection in qdrant.get_collections().collections:
                    if collection.name.startswith(prefixe + "_"):
                        qdrant.delete_collection(collection.name)
            finally:
                qdrant.close()


GRAINE = Path(__file__).resolve().parents[1] / "data" / "maintenance" / "parc_demo.json"


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_TESTS") != "1",
    reason="Modèle d'analyse réel (Ollama) requis : RUN_MODEL_TESTS=1",
)
def test_maintenance_brouillon_approbation_et_second_clic(
    tmp_path, monkeypatch, secret
):
    """API réelle, vraie clé, vrai serveur de maintenance et vrai modèle d'analyse."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "maintenance").mkdir()
    shutil.copy(GRAINE, tmp_path / "maintenance" / "parc_demo.json")
    cles = comptes.creer_comptes_demo()
    entetes = {"Authorization": f"Bearer {cles['tech.casa']}"}
    monkeypatch.setattr(graph, "MEMOIRE", InMemorySaver())
    question = "IMP-CASA-01 fait des bourrages papier depuis ce matin"
    with (
        serveur_maintenance() as url,
        TestClient(api_main.app, base_url=config.API_URL) as api,
    ):
        monkeypatch.setattr(client, "MAINTENANCE_MCP_URL", url)
        reponse = api.post("/questions", json={"question": question}, headers=entetes)
        assert reponse.status_code == 200, reponse.text
        corps = reponse.json()
        if corps["statut"] != "approbation_requise":
            # Le modèle n'a pas jugé de ticket nécessaire : la réponse reste
            # fondée sur l'historique de la graine.
            assert "2026-10-30" in corps["reponse"]
            return
        brouillon = corps["brouillon"]
        route = f"/conversations/{corps['conversation_id']}/approbation"
        decision = {"decision": "approuver", "empreinte": brouillon["empreinte"]}
        premier = api.post(route, json=decision, headers=entetes)
        second = api.post(route, json=decision, headers=entetes)
    assert premier.status_code == second.status_code == 200, premier.text
    ticket = premier.json()["ticket"]
    assert ticket["id"].startswith("T-") and ticket["equipement"] == "IMP-CASA-01"
    # Le fil terminé renvoie le résultat enregistré : aucune seconde création.
    assert second.json()["ticket"] == ticket
    with base_maintenance.connexion() as conn:
        enregistre = base_maintenance.ticket_par_brouillon(conn, brouillon["id"])
    assert enregistre["id"] == ticket["id"]
    assert enregistre["titre"] == brouillon["titre"]
    assert enregistre["description"] == brouillon["description"]
