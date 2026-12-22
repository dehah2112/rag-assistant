"""Recherche vectorielle : charge l'index FAISS et renvoie les morceaux les plus proches."""
from __future__ import annotations

import json
from dataclasses import dataclass

import faiss

from .config import Settings
from .embeddings import load_embedder


@dataclass
class Hit:
    doc: str
    title: str
    chunk_index: int
    text: str
    score: float


class VectorStore:
    def __init__(self, settings: Settings):
        d = settings.index_dir
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(d / "faiss.index"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        self.embedder = load_embedder(meta["embedder"], meta["model"], d)

    def search(self, query: str, k: int) -> list[Hit]:
        q = self.embedder.encode([query])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            Hit(score=float(s), **self.chunks[i])
            for s, i in zip(scores[0], ids[0])
            if i >= 0
        ]
