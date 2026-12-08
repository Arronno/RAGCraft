"""
Split extracted text into chunks for semantic search.
"""

import logging

from collections.abc import Sequence
from langchain_core.documents import Document
from src.ingestion.loader import LoadedText, PDFPage
from langchain_text_splitters import RecursiveCharacterTextSplitter


logger = logging.getLogger(name=__name__)


def chunk_documents(
    documents: Sequence[LoadedText],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Document]:
    """
    Split each document or PDF page and keep its source on every chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[Document] = []

    for document in documents:
        metadata: dict[str, str | int] = {"filename": document.filename}
        if isinstance(document, PDFPage):
            metadata["page_number"] = document.page_number

        chunks.extend(
            splitter.create_documents(texts=[document.text], metadatas=[metadata])
        )

    logger.info(msg=f"Created {len(chunks)} chunks from {len(documents)} input items")
    return chunks
