"""Embeddings textuels BGE-M3 servis par Ollama."""

from functools import cache

from llama_index.embeddings.ollama import OllamaEmbedding

from maintidoc.config import EMBEDDING_MODEL, OLLAMA_URL


@cache
def embeddings():
    # BGE-M3 utilise les mêmes embeddings pour questions et passages, sans préfixe.
    return OllamaEmbedding(
        model_name=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
        embed_batch_size=16,
        ollama_additional_kwargs={"num_gpu": 0, "num_ctx": 8192},
        client_kwargs={"timeout": 90},
    )
