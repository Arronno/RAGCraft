"""
Initialize the FastAPI backend and its shared resources.
"""

import os

from fastapi import FastAPI
from dotenv import load_dotenv
from src.api.routes import router
from contextlib import asynccontextmanager
from src.logging_config import configure_logging
from src.llm.llm_client import build_answer_chain
from src.vectorDB.vector_store import open_collection
from src.embeddings.embedder import load_embedding_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load settings and initialize resources once per server process.
    """
    load_dotenv()
    log_file = os.getenv(key="RAGCRAFT_LOG_FILE") or "./logs/ragcraft.log"
    configure_logging(log_file=log_file)
    state = app.state
    state.chunk_size = int(os.getenv(key="CHUNK_SIZE", default="800"))
    state.chunk_overlap = int(os.getenv(key="CHUNK_OVERLAP", default="100"))
    state.retrieval_top_k = int(os.getenv(key="RETRIEVAL_TOP_K", default="4"))
    if not 0 <= state.chunk_overlap < state.chunk_size or state.retrieval_top_k < 1:
        raise ValueError("Set CHUNK_SIZE > CHUNK_OVERLAP >= 0 and RETRIEVAL_TOP_K >= 1.")

    state.answer_chain = build_answer_chain()
    state.collection = open_collection()
    state.embedding_model = load_embedding_model()
    yield


app = FastAPI(title="RAGCraft", lifespan=lifespan)
app.include_router(router=router)
