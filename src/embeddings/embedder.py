"""
Turn document text and questions into vectors on the CPU.
"""

import os
import logging

from collections.abc import Sequence
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(name=__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """
    Load the configured embedding model on the CPU for reuse.
    """
    model_name = model_name or os.getenv(key="EMBEDDING_MODEL") or DEFAULT_MODEL
    model = SentenceTransformer(model_name_or_path=model_name, device="cpu")
    logger.info(msg="Loaded embedding model on CPU")
    return model


def embed_documents(
    model: SentenceTransformer,
    texts: Sequence[str],
) -> list[list[float]]:
    """
    Return one normalized vector for each text, in input order.
    """
    vectors = model.encode_document(inputs=list(texts), normalize_embeddings=True).tolist()
    logger.info(msg=f"Created {len(vectors)} document embeddings")
    return vectors


def embed_query(model: SentenceTransformer, question: str) -> list[float]:
    """
    Return one normalized vector for a search question.
    """
    vector = model.encode_query(inputs=question, normalize_embeddings=True).tolist()
    logger.debug(msg="Created query embedding")
    return vector
