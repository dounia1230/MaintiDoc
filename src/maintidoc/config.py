"""Réglages des modèles locaux, adresses des services et chemins de données."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
# Avec le paquet kernels (tiré par transformers), transformers télécharge du code
# compilé depuis le Hub : aucun code distant non vérifié ne doit s'exécuter ici.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
DATA = ROOT / "data"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:4b")
# CLIP multilingue (FR/EN) : recherche texte → image et photo → figure.
CLIP_MODEL = os.getenv("CLIP_MODEL", "xlm-roberta-base-ViT-B-32")
CLIP_CHECKPOINT = os.getenv("CLIP_CHECKPOINT", "laion5b_s13b_b90k")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
VISION_MODEL = os.getenv("VISION_MODEL", CHAT_MODEL)
# Description des images (figures à l'indexation, photo à la question) : Ollama par
# défaut ; qwen_vl charge Qwen2.5-VL 4 bits sur le GPU, avec un adaptateur LoRA facultatif.
VLM_BACKEND = os.getenv("VLM_BACKEND", "ollama").strip().lower()
QWEN_VL_MODEL = os.getenv("QWEN_VL_MODEL", "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit")
QWEN_VL_ADAPTATEUR = os.getenv("QWEN_VL_ADAPTATEUR") or None
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_PREFIX = os.getenv("QDRANT_PREFIX", "maintidoc")
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:24001/mcp")
# Adresse d'écoute des serveurs MCP : 127.0.0.1 en local, 0.0.0.0 dans un conteneur.
MCP_ECOUTE = os.getenv("MCP_ECOUTE", "127.0.0.1")
MAINTENANCE_MCP_URL = os.getenv("MAINTENANCE_MCP_URL", "http://127.0.0.1:24002/mcp")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8010")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
LONGUEUR_MAX_QUESTION = 2000
# Limites d'appels par utilisateur et par minute : questions (modèle), toutes les
# requêtes authentifiées de l'API, messages reçus par le bot.
LIMITE_QUESTIONS_MINUTE = int(os.getenv("LIMITE_QUESTIONS_MINUTE", "10"))
LIMITE_REQUETES_MINUTE = int(os.getenv("LIMITE_REQUETES_MINUTE", "120"))
LIMITE_BOT_MINUTE = int(os.getenv("LIMITE_BOT_MINUTE", "20"))
# Bot Telegram : jeton donné par @BotFather (secret, dans .env uniquement).
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
# Bot Discord : jeton du Developer Portal (secret, dans .env uniquement). DISCORD_GUILD_ID,
# facultatif, publie les commandes slash tout de suite sur ce serveur.
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "")
DISCORD_GUILD_ID = os.getenv("DISCORD_GUILD_ID", "")


def signature_vision() -> str:
    """Modèle qui décrit les images : clé du cache des descriptions et de l'index.

    Avec Ollama, la signature reste VISION_MODEL : descriptions et index existants restent
    valables. Lue au moment de l'appel, pour suivre les réglages remplacés dans les tests.
    """
    if VLM_BACKEND == "ollama":
        return VISION_MODEL
    return f"{VLM_BACKEND}:{QWEN_VL_MODEL}:{QWEN_VL_ADAPTATEUR or ''}"


def _active(nom: str) -> bool:
    return os.getenv(nom, "0").strip().lower() in {"1", "true", "oui", "yes"}


# Recherche du RAG : fusion RRF de BM25 et BGE-M3, puis reranker (RERANKER_MODEL,
# modèle de base ou dossier d'une version adaptée). Désactivés par défaut.
RECHERCHE_RRF = _active("RECHERCHE_RRF")
RECHERCHE_RERANKER = _active("RECHERCHE_RERANKER")
# OCR local des pages scannées : Tesseract intégré à PyMuPDF, langues séparées par +.
OCR_LANGUES = os.getenv("OCR_LANGUES", "fra+eng")
OCR_DPI = int(os.getenv("OCR_DPI", "300"))

DOSSIERS = {
    "documents": "documents",
    "images": "images",
    "figures": "processed/figures",
    "descriptions": "processed/descriptions",
    "datasets": "datasets",
    "modeles": "modeles",
}


def dossier(nom: str) -> Path:
    """Sous-dossier de données, calculé à l'appel pour suivre DATA (tests, conteneurs)."""
    return DATA / DOSSIERS[nom]


def dossier_tessdata() -> Path:
    """Fichiers de langue Tesseract (*.traineddata) : OCR_TESSDATA ou data/modeles/tessdata."""
    chemin = os.getenv("OCR_TESSDATA")
    return Path(chemin) if chemin else dossier("modeles") / "tessdata"
