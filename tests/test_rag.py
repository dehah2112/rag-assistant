import os
import shutil
import tempfile
from dataclasses import replace

import pytest

os.environ["EMBEDDER"] = "tfidf"
os.environ["LLM_PROVIDER"] = "none"
os.environ["INDEX_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingest import build_index, chunk_text  # noqa: E402
from app.rag import REFUSAL, answer_question  # noqa: E402
from app.store import VectorStore  # noqa: E402


@pytest.fixture(scope="module")
def env():
    s = get_settings()
    build_index(s)
    yield s, VectorStore(s)
    shutil.rmtree(s.index_dir, ignore_errors=True)


def test_chunking_overlap():
    words = " ".join(f"m{i}" for i in range(250))
    chunks = chunk_text(words, 100, 20)
    assert len(chunks) == 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]


def test_search_finds_right_document(env):
    s, store = env
    hits = store.search("Comment réinitialiser mon mot de passe ?", 3)
    assert hits[0].doc == "mot-de-passe.md"


def test_out_of_scope_is_refused(env):
    s, store = env
    a = answer_question("Quelle est la capitale du Japon ?", store, s, None)
    assert a.refused and a.answer == REFUSAL and a.sources == []


def test_extractive_answer_has_source(env):
    s, store = env
    a = answer_question("Quels sont les horaires du support informatique ?", store, s, None)
    assert not a.refused and a.sources[0]["doc"] == "support.md"


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def generate(self, system, user):
        assert "<extraits>" in user
        return self.text, {"input_tokens": 10, "output_tokens": 5}


def test_llm_answer_keeps_only_cited_sources(env):
    s, store = env
    s = replace(s, min_score=0.01)  # on teste ici la génération, pas le seuil
    a = answer_question("Quelle est la taille maximale d'une pièce jointe ?", store, s, FakeLLM("La limite est de 25 Mo [1]."))
    assert not a.refused and [x["id"] for x in a.sources] == [1]


def test_llm_answer_without_citation_is_rejected(env):
    s, store = env
    s = replace(s, min_score=0.01)
    a = answer_question("Quelle est la taille maximale d'une pièce jointe ?", store, s, FakeLLM("La limite est de 25 Mo."))
    assert a.refused


def test_llm_says_not_found(env):
    s, store = env
    s = replace(s, min_score=0.01)
    a = answer_question("Quelle est la taille maximale d'une pièce jointe ?", store, s, FakeLLM("NON_TROUVE"))
    assert a.refused


def test_api(env):
    from app.main import app

    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/ask", json={"question": "Comment ajouter une imprimante réseau ?"})
        assert r.status_code == 200 and r.json()["sources"][0]["doc"] == "imprimantes.md"
        assert c.post("/ask", json={"question": "a"}).status_code == 422
