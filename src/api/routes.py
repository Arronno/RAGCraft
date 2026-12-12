"""
Expose document ingestion and grounded question answering over HTTP.
"""

import re
import logging
import pymupdf

from typing import Annotated
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from google.genai.errors import APIError
from pathlib import Path, PureWindowsPath
from src.ingestion.loader import extract_text
from src.chunking.chunker import chunk_documents
from src.vectorDB.vector_store import store_chunks
from src.retrieval.retriever import retrieve_chunks
from src.embeddings.embedder import embed_documents
from pydantic import BaseModel, PositiveInt, StringConstraints
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError


router = APIRouter()
logger = logging.getLogger(name=__name__)
INSUFFICIENT_CONTEXT = "I could not find enough information in the uploaded documents."


class UploadResponse(BaseModel):
    """
    Files processed and the number of chunks prepared for storage.
    """

    filenames: list[str]
    chunk_count: int


class QueryRequest(BaseModel):
    """
    A question and an optional override for the retrieval count.
    """

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    top_k: PositiveInt | None = None


class SourceReference(BaseModel):
    """
    Map a numbered citation to its filename and optional PDF page.
    """

    citation: int
    filename: str
    page_number: int | None = None


class QueryResponse(BaseModel):
    """
    Answer text and the sources it cites.
    """

    answer: str
    sources: list[SourceReference]


@router.get(path="/health")
def health(request: Request) -> dict[str, str | bool]:
    """
    Report backend availability and whether Gemini is configured.
    """
    return {"status": "ok", "gemini_configured": request.app.state.answer_chain is not None}


@router.post(path="/documents", status_code=201)
def upload_documents(
    request: Request,
    files: Annotated[list[UploadFile], File(min_length=1)],
) -> UploadResponse:
    """
    Process uploaded files and store their chunks and embeddings.
    """
    state = request.app.state
    filenames = []
    chunks = []

    for upload in files:
        filename = PureWindowsPath(upload.filename or "").name
        if not filename or filename == ".." or "\x00" in filename:
            raise HTTPException(status_code=400, detail="A valid document filename is required.")

        with TemporaryDirectory() as directory:
            path = Path(directory) / filename
            with path.open(mode="wb") as destination:
                copyfileobj(fsrc=upload.file, fdst=destination)
            try:
                documents = extract_text(filename=path)
            except (ValueError, pymupdf.FileDataError) as error:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not read document: {filename}",
                ) from error

        document_chunks = chunk_documents(
            documents=documents,
            chunk_size=state.chunk_size,
            chunk_overlap=state.chunk_overlap,
        )
        if not document_chunks:
            raise HTTPException(status_code=400, detail=f"No extractable text: {filename}")

        filenames.append(filename)
        chunks.extend(document_chunks)

    vectors = embed_documents(
        model=state.embedding_model,
        texts=[chunk.page_content for chunk in chunks],
    )
    store_chunks(collection=state.collection, chunks=chunks, embeddings=vectors)
    return UploadResponse(filenames=filenames, chunk_count=len(chunks))


@router.post(path="/query")
def query_documents(request: Request, query: QueryRequest) -> QueryResponse:
    """
    Retrieve relevant passages and generate an answer with source references.
    """
    state = request.app.state
    results = retrieve_chunks(
        model=state.embedding_model,
        collection=state.collection,
        question=query.question,
        top_k=query.top_k or state.retrieval_top_k,
    )
    if not any(results.get("documents") or []):
        return QueryResponse(answer=INSUFFICIENT_CONTEXT, sources=[])

    if state.answer_chain is None:
        raise HTTPException(
            status_code=503,
            detail="Configure GEMINI_API_KEY to generate answers.",
        )

    try:
        answer = state.answer_chain.invoke(
            input={"question": query.question, "results": results},
        ).strip()
    except (APIError, ChatGoogleGenerativeAIError) as error:
        provider_error = error.__cause__ or error
        rate_limited = getattr(provider_error, "code", None) == 429
        logger.warning(msg=f"Gemini request failed ({type(provider_error).__name__})")
        if rate_limited:
            raise HTTPException(
                status_code=429,
                detail="Gemini rate limit reached. Try again shortly.",
            ) from error
        raise HTTPException(status_code=502, detail="Gemini could not generate an answer.") from error

    metadata = (results.get("metadatas") or [[]])[0]
    citations = re.findall(pattern=r"\[([1-9][0-9]{0,8})\]", string=answer)
    sources = []
    for label in dict.fromkeys(citations):
        number = int(label)
        if number > len(metadata):
            continue
        source = metadata[number - 1] or {}
        filename = source.get("filename")
        if isinstance(filename, str):
            page_number = source.get("page_number")
            sources.append(
                SourceReference(
                    citation=number,
                    filename=filename,
                    page_number=page_number if isinstance(page_number, int) else None,
                )
            )

    return QueryResponse(answer=answer or INSUFFICIENT_CONTEXT, sources=sources)
