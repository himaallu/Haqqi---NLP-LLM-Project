"""
Cross-encoder reranking of pooled candidate articles (Phase 3 baseline, CPU).

Usage (from the repo root, after run_retrieval.py has written rankings_test.csv):
    python src/paper/rerank.py            # test set only (about 20 minutes on CPU)

For each test question, the candidates are the union of the top 10 articles of
BM25, dense, hybrid and two-hop. BAAI/bge-reranker-v2-m3 (multilingual) scores
every (question, article) pair, reading the article in the question's language.
run_retrieval.py then turns the scores into three methods:
  rerank_hybrid    hybrid's top 10 re-ordered by the reranker  (standard strong baseline)
  rerank_two_hop   two-hop's top 10 re-ordered by the reranker (does a reranker help ours?)
  rerank_pooled    all pooled candidates ranked by the reranker alone

Output: results/paper/rerank_scores.csv (question_id, article, score), resumable.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.paper import data  # noqa: E402

RANKINGS = "results/paper/rankings_test.csv"
OUT = "results/paper/rerank_scores.csv"
POOLED_FROM = ("bm25", "dense", "hybrid_bm25_dense", "two_hop")
MODEL = "BAAI/bge-reranker-v2-m3"


def main():
    from sentence_transformers import CrossEncoder
    ranks = pd.read_csv(RANKINGS, dtype=str, keep_default_na=False)
    questions, articles = data.load_questions(), data.load_articles()
    labels, _ = data.load_labels()
    art = {(r.article, r.lang): f"{r.title}. {r.text}" for r in articles.itertuples()}
    done = set()
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT, dtype=str)["question_id"])
    model = CrossEncoder(MODEL, max_length=512, device="cpu")
    todo = [q for q in ranks["question_id"].unique() if q not in done]
    print(f"{len(todo)} questions to rerank")
    for i, qid in enumerate(todo, 1):
        r = ranks[(ranks["question_id"] == qid) & ranks["method"].isin(POOLED_FROM)]
        cands = sorted({int(a) for t in r["top10"] for a in t.split(";") if a})
        lang = labels.loc[qid, "lang"] if qid in labels.index else "en"
        lang = lang if lang in ("ar", "en") else "en"
        scores = model.predict([(questions.loc[qid, "text"], art[(a, lang)]) for a in cands]) if cands else []
        rows = pd.DataFrame({"question_id": qid, "article": cands, "score": [float(s) for s in scores]})
        rows.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
