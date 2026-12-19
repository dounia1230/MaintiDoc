"""Découpage des pages en passages d'environ 256 mots."""

import re

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode


def decouper(documents: list[Document]) -> list[TextNode]:
    # Tokenisation locale explicite : aucun modèle/API distant n'est utilisé.
    splitter = SentenceSplitter(
        chunk_size=256,
        chunk_overlap=32,
        tokenizer=str.split,
        chunking_tokenizer_fn=lambda texte: re.split(r"(?<=[.!?])\s+|\n\n", texte),
    )
    return splitter.get_nodes_from_documents(documents)
