"""Docker Compose et image : services attendus, versions figées, ports locaux, secrets hors image."""

import re

import pytest
import yaml

from maintidoc import config

SERVICES_APPLICATIFS = {"api", "mcp", "maintenance", "streamlit", "bot", "discord"}


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(
        (config.ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )


def test_services_attendus(compose):
    assert set(compose["services"]) == SERVICES_APPLICATIFS | {"qdrant", "ollama"}
    # Le bot exige un jeton Telegram, Ollama peut tourner sur l'hôte : profils facultatifs.
    assert compose["services"]["bot"]["profiles"] == ["bot"]
    assert compose["services"]["ollama"]["profiles"] == ["ollama"]


def test_images_aux_versions_figees(compose):
    for nom, service in compose["services"].items():
        image = service["image"]
        assert re.fullmatch(r"[\w./-]+:v?\d[\w.-]*", image), (nom, image)
    assert {compose["services"][nom]["image"] for nom in SERVICES_APPLICATIFS} == {
        "maintidoc:0.1.0"
    }


def test_ports_publies_sur_l_hote_local_seulement(compose):
    publies = {
        nom: service.get("ports", []) for nom, service in compose["services"].items()
    }
    assert all(
        port.startswith("127.0.0.1:") for ports in publies.values() for port in ports
    )
    # Les serveurs MCP ne sont joignables que depuis le réseau Compose.
    assert publies["mcp"] == [] and publies["maintenance"] == []
    assert publies["api"] == ["127.0.0.1:8010:8010"]
    assert publies["streamlit"] == ["127.0.0.1:8503:8503"]


def test_adresses_internes_et_secrets_hors_du_fichier(compose):
    for nom in SERVICES_APPLICATIFS:
        service = compose["services"][nom]
        environnement = service["environment"]
        assert environnement["QDRANT_URL"] == "http://qdrant:6333"
        assert environnement["MCP_URL"] == "http://mcp:24001/mcp"
        assert environnement["MAINTENANCE_MCP_URL"] == "http://maintenance:24002/mcp"
        assert environnement["API_URL"] == "http://api:8010"
        assert environnement["MCP_ECOUTE"] == "0.0.0.0"
        assert "MAINTIDOC_SECRET" not in environnement
        assert "TELEGRAM_BOT_TOKEN" not in environnement
        assert "DISCORD_BOT_TOKEN" not in environnement
        assert service["env_file"] == [{"path": ".env", "required": False}]
    for nom in ("api", "mcp", "maintenance", "bot", "discord"):
        assert "./data:/app/data" in compose["services"][nom]["volumes"]


def test_image_figee_sans_secret_ni_donnees():
    dockerfile = (config.ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11.14-slim-bookworm" in dockerfile
    assert "COPY --from=ghcr.io/astral-sh/uv:0.11.14" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert re.search(r"^USER maintidoc$", dockerfile, re.M)
    ignores = (config.ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {".env", "data", "outputs", ".venv", ".git"} <= set(ignores)


def test_compose_declare_le_bot_discord(compose):
    discord = compose["services"]["discord"]
    # Comme le bot Telegram : profil facultatif, il exige un jeton dans .env.
    assert discord["profiles"] == ["bot"]
    assert discord["command"] == ["maintidoc-discord"]
    assert discord["depends_on"] == ["api"]
    exemple = (config.ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^DISCORD_BOT_TOKEN=$", exemple, re.MULTILINE)
    assert "DISCORD_GUILD_ID" not in exemple  # bot en message privé seulement
