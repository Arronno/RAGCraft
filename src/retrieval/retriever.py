"""
Find stored passages that match a question.
"""

from chromadb.api.types import QueryResult
from src.embeddings.embedder import embed_query
from src.vectorDB.vector_store import search_chunks
from sentence_transformers import SentenceTransformer
from chromadb.api.models.Collection import Collection


def retrieve_chunks(
    model: SentenceTransformer,
    collection: Collection,
    question: str,
    *,
    top_k: int = 4,
) -> QueryResult:
    """
    Embed the question and return Chroma's matches with source metadata.
    """
    query_embedding = embed_query(model=model, question=question)

    return search_chunks(
        collection=collection,
        query_embedding=query_embedding,
        top_k=top_k,
    )
