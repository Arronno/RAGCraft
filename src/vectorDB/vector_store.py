"""
Store document chunks and search their embeddings in local ChromaDB.
"""

import os
import json
import logging
import chromadb

from pathlib import Path
from hashlib import sha256
from collections.abc import Sequence
from chromadb.api.types import QueryResult
from langchain_core.documents import Document
from chromadb.api.models.Collection import Collection


logger = logging.getLogger(name=__name__)


def open_collection(
    persist_dir: str | Path | None = None,
    *,
    collection_name: str = "ragcraft_chunks",
) -> Collection:
    """
    Open a persistent collection that uses cosine distance and supplied vectors.
    """
    path = persist_dir or os.getenv(key="CHROMA_PERSIST_DIR") or "./data/chroma"
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        # Rank nearby vectors by cosine distance in the HNSW index.
        configuration={"hnsw": {"space": "cosine"}},
    )


def store_chunks(
    collection: Collection,
    chunks: Sequence[Document],
    embeddings: Sequence[list[float]],
) -> None:
    """
    Store each chunk with its vector and source metadata.

    Repeating the same text from the same source updates the existing record.
    """
    records = {}
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        identity = json.dumps(
            obj=[chunk.page_content, chunk.metadata],
            sort_keys=True,
        )
        # Hash the text and metadata so re-uploading the same chunk reuses its ID.
        chunk_id = sha256(identity.encode(encoding="utf-8")).hexdigest()
        records[chunk_id] = (chunk, embedding)

    if not records:
        return

    # Insert new chunk IDs and update existing IDs so retries avoid duplicates.
    collection.upsert(
        ids=list(records),
        documents=[chunk.page_content for chunk, _ in records.values()],
        metadatas=[chunk.metadata or None for chunk, _ in records.values()],
        embeddings=[embedding for _, embedding in records.values()],
    )
    logger.info(msg=f"Stored {len(records)} unique chunks in ChromaDB")


def search_chunks(
    collection: Collection,
    query_embedding: list[float],
    *,
    top_k: int = 4,
) -> QueryResult:
    """
    Return the nearest chunks, source metadata and cosine distances.
    """
    return collection.query(query_embeddings=[query_embedding], n_results=top_k)
