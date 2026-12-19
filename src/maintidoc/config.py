"""Réglages des modèles locaux, adresses des services et chemins de données."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:4b")
CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-32")
CLIP_CHECKPOINT = os.getenv("CLIP_CHECKPOINT", "openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
VISION_MODEL = os.getenv("VISION_MODEL", CHAT_MODEL)
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_PREFIX = os.getenv("QDRANT_PREFIX", "maintidoc")
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:24001/mcp")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8010")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
LONGUEUR_MAX_QUESTION = 2000

DOSSIERS = {
    "documents": "documents",
    "images": "images",
    "figures": "processed/figures",
    "descriptions": "processed/descriptions",
    "datasets": "datasets",
}


def dossier(nom: str) -> Path:
    """Sous-dossier de données, calculé à l'appel pour suivre DATA (tests, conteneurs)."""
    return DATA / DOSSIERS[nom]
