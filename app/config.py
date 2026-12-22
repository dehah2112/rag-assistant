"""Configuration lue depuis les variables d'environnement (voir .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = Path(os.getenv("DOCS_DIR", ROOT / "data" / "docs"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", ROOT / "index"))
    embedder: str = os.getenv("EMBEDDER", "fastembed")  # fastembed | tfidf
    embed_model: str = os.getenv(
        "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    chunk_words: int = int(os.getenv("CHUNK_WORDS", "120"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "30"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Seuil de refus : en dessous, on répond "je ne sais pas" SANS appeler le LLM.
    # À régler avec `python -m eval.run_eval` (voir README).
    min_score: float | None = (
        float(os.environ["MIN_SCORE"]) if os.getenv("MIN_SCORE") else None
    )
    llm_provider: str = os.getenv("LLM_PROVIDER", "none")  # none | anthropic | openai
    llm_model: str = os.getenv("LLM_MODEL", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "60"))

    def threshold(self) -> float:
        if self.min_score is not None:
            return self.min_score
        return 0.12 if self.embedder == "tfidf" else 0.35


def get_settings() -> Settings:
    return Settings()
