"""Ingestion : lit les documents, les découpe en morceaux, calcule les embeddings, construit l'index FAISS.

Usage : python -m app.ingest
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import faiss

from .config import Settings, get_settings
from .embeddings import build_embedder


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Fenêtre glissante par mots (size mots, chevauchement overlap mots)."""
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    if not words or words == [""]:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def load_chunks(settings: Settings) -> list[dict]:
    chunks: list[dict] = []
    files = sorted(
        p for p in settings.docs_dir.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    for path in files:
        raw = read_document(path)
        title = next((l.lstrip("# ").strip() for l in raw.splitlines() if l.startswith("#")), path.stem)
        for i, piece in enumerate(chunk_text(raw, settings.chunk_words, settings.chunk_overlap)):
            chunks.append(
                {"doc": path.name, "title": title, "chunk_index": i, "text": piece}
            )
    return chunks


def build_index(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    chunks = load_chunks(settings)
    if not chunks:
        raise SystemExit(f"Aucun document trouvé dans {settings.docs_dir}")
    embedder = build_embedder(settings.embedder, settings.embed_model)
    texts = [f"{c['title']}. {c['text']}" for c in chunks]
    embedder.fit(texts)
    vectors = embedder.encode(texts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(settings.index_dir / "faiss.index"))
    (settings.index_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    (settings.index_dir / "meta.json").write_text(
        json.dumps({"embedder": settings.embedder, "model": settings.embed_model}), encoding="utf-8"
    )
    embedder.save(settings.index_dir)
    return len(chunks)


if __name__ == "__main__":
    n = build_index()
    print(f"Index construit : {n} morceaux")
