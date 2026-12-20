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
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_PREFIX = os.getenv("QDRANT_PREFIX", "maintidoc")
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:24001/mcp")
MAINTENANCE_MCP_URL = os.getenv("MAINTENANCE_MCP_URL", "http://127.0.0.1:24002/mcp")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8010")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
LONGUEUR_MAX_QUESTION = 2000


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
