"""API FastAPI : POST /ask, GET /health."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import get_settings
from .ingest import build_index
from .llm import build_llm
from .rag import answer_question
from .store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(message)s")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    top_score: float
    latency_ms: int
    usage: dict
    sources: list[dict]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not (settings.index_dir / "faiss.index").exists():
        build_index(settings)  # première exécution : on construit l'index
    app.state.settings = settings
    app.state.store = VectorStore(settings)
    app.state.llm = build_llm(settings)
    yield


app = FastAPI(title="Assistant RAG de support informatique", lifespan=lifespan)


@app.get("/health")
def health():
    s = app.state.settings
    return {
        "status": "ok",
        "chunks": len(app.state.store.chunks),
        "embedder": s.embedder,
        "llm": s.llm_provider,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    a = answer_question(req.question, app.state.store, app.state.settings, app.state.llm)
    return AskResponse(
        answer=a.answer,
        refused=a.refused,
        top_score=a.top_score,
        latency_ms=a.latency_ms,
        usage=a.usage,
        sources=a.sources,
    )
