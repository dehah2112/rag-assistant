"""Deux moteurs d'embeddings derrière la même interface.

- fastembed : vrais embeddings multilingues (ONNX, sans PyTorch). Utilisé en production.
- tfidf     : TF-IDF dense, sans téléchargement. Sert aux tests hors ligne.
Les vecteurs sont normalisés : le produit scalaire (FAISS IndexFlatIP) = similarité cosinus.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model: str):
        from fastembed import TextEmbedding  # import tardif : lourd

        self.model_name = model
        self._model = TextEmbedding(model)

    def fit(self, texts: list[str]) -> None:  # rien à apprendre
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts))))

    def save(self, directory: Path) -> None:
        return None


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, vectorizer=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = vectorizer or TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True
        )

    def fit(self, texts: list[str]) -> None:
        self._vec.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self._vec.transform(texts).toarray())

    def save(self, directory: Path) -> None:
        with open(directory / "tfidf.pkl", "wb") as f:
            pickle.dump(self._vec, f)


def build_embedder(kind: str, model: str) -> Embedder:
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model)
    raise ValueError(f"EMBEDDER inconnu : {kind}")


def load_embedder(kind: str, model: str, directory: Path) -> Embedder:
    if kind == "tfidf":
        with open(directory / "tfidf.pkl", "rb") as f:
            return TfidfEmbedder(pickle.load(f))  # fichier produit par ingest.py
    return build_embedder(kind, model)
