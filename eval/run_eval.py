"""Évaluation du RAG : qualité de la recherche et du refus hors périmètre.

Usage :
  python -m eval.run_eval            # recherche + refus (gratuit, sans LLM)
  python -m eval.run_eval --with-llm # ajoute la génération (utilise LLM_PROVIDER)

Métriques :
  hit@1 / hit@k : le bon document est-il 1er / parmi les k premiers ?
  refus         : à un seuil donné, bloque-t-on les questions hors périmètre sans bloquer les bonnes ?
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from app.config import get_settings
from app.ingest import build_index
from app.llm import build_llm
from app.rag import answer_question
from app.store import VectorStore

QUESTIONS = Path(__file__).parent / "questions.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    if not (s.index_dir / "faiss.index").exists():
        build_index(s)
    store = VectorStore(s)
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    ans_qs = [q for q in qs if q["doc"]]
    out_qs = [q for q in qs if not q["doc"]]

    rows, lat = [], []
    for q in qs:
        t = time.perf_counter()
        hits = store.search(q["q"], s.top_k)
        lat.append((time.perf_counter() - t) * 1000)
        rows.append((q, hits))

    hit1 = sum(1 for q, h in rows if q["doc"] and h and h[0].doc == q["doc"])
    hitk = sum(1 for q, h in rows if q["doc"] and any(x.doc == q["doc"] for x in h))
    print(f"Questions : {len(ans_qs)} avec réponse, {len(out_qs)} hors périmètre")
    print(f"hit@1 = {hit1}/{len(ans_qs)} ({hit1/len(ans_qs):.0%})")
    print(f"hit@{s.top_k} = {hitk}/{len(ans_qs)} ({hitk/len(ans_qs):.0%})")
    print(f"Latence de recherche moyenne : {statistics.mean(lat):.1f} ms")

    top_ans = [h[0].score for q, h in rows if q["doc"] and h]
    top_out = [h[0].score for q, h in rows if not q["doc"] and h]
    print(f"\nScore max moyen : questions valides {statistics.mean(top_ans):.3f} | hors périmètre {statistics.mean(top_out):.3f}")
    print("\nSeuil  | questions valides acceptées | hors périmètre refusées")
    best = (0.0, 0.0)
    for th in [x / 100 for x in range(5, 71, 5)]:
        ok = sum(1 for v in top_ans if v >= th) / len(top_ans)
        refused = sum(1 for v in top_out if v < th) / len(top_out)
        mark = ""
        if ok + refused > sum(best):
            best, mark = (ok, refused), "  <- meilleur compromis jusqu'ici"
        print(f"{th:5.2f}  | {ok:27.0%} | {refused:22.0%}{mark}")
    print(f"\nSeuil actuel (MIN_SCORE) : {s.threshold()}")

    if args.with_llm:
        llm = build_llm(s)
        if llm is None:
            raise SystemExit("Définis LLM_PROVIDER (anthropic ou openai) pour --with-llm")
        cited = refused_ok = 0
        times = []
        for q in qs:
            a = answer_question(q["q"], store, s, llm)
            times.append(a.latency_ms)
            if q["doc"] and not a.refused and a.sources:
                cited += 1
            if not q["doc"] and a.refused:
                refused_ok += 1
        print(f"\nDe bout en bout : réponses citées {cited}/{len(ans_qs)} | refus corrects {refused_ok}/{len(out_qs)} | latence moyenne {statistics.mean(times):.0f} ms")


if __name__ == "__main__":
    main()
