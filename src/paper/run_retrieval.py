"""
Run the statute-retrieval baselines and ablations for the paper.

Usage (from the repo root, CPU only; the first run downloads BGE-M3, about 2.3 GB,
to embed the 74 articles once):
    python src/paper/run_retrieval.py

Two evaluation sets:
  test  the 91 test questions with the author's blind labels; hop 1 may only borrow
        from TRAINING questions (no test question is ever a neighbour)
  loo   all 451 labelled questions, leave-one-out (each question searched against
        the other 450); silver types, so a larger but noisier secondary check
Gold articles: per-question labels if data/gold/gold_articles.csv exists, else the
type-to-article map (questions of type "other" are then not scored).

Phase 3 inputs, used automatically when present:
  results/paper/llm/qwen3-8b.jsonl  LLM outputs from notebooks/paper_phase3_llm.ipynb (Colab):
                                    hyde_* (search with an LLM-written lawyer answer) and llm_picks
  results/paper/rerank_scores.csv   cross-encoder scores from src/paper/rerank.py (test set):
                                    rerank_hybrid, rerank_two_hop, rerank_pooled

Outputs in results/paper/:
  retrieval_main.csv       every method: mean and 95% CI of each metric, per language
  significance.csv         each method against the main two-hop method (paired tests)
  pool_size.csv            hop-1 pool size ablation (5 random subsets per size)
  rankings_<set>.csv       top-10 articles and hop-1 neighbours per question (error analysis)
  summary.md               the main tables in readable form
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.paper import data  # noqa: E402
from src.paper.metrics import bootstrap_ci, holm, mcnemar, paired_permutation, per_question  # noqa: E402
from src.paper.retrieval import BM25, Bridge, Dense, TwoHop, rrf  # noqa: E402

OUT = "results/paper"
LLM_FILE = "results/paper/llm/qwen3-8b.jsonl"
RERANK_FILE = "results/paper/rerank_scores.csv"
HYDE_VECS = "data/embeddings/hyde_qwen3-8b_bge_m3.npz"
ARTICLE_VECS = "data/embeddings/articles_bge_m3.npz"
MAIN = "two_hop"                                       # the method every comparison is against
REPORT = ["hit@1", "hit@3", "hit@5", "recall@3", "recall@10", "mrr", "ndcg@10"]

# ablations of the main method: name -> setting (default TwoHop() is the main method)
ABLATIONS = {
    "two_hop": TwoHop(),
    "abl_questions_only": TwoHop(neighbour_text="question"),
    "abl_no_type_filter": TwoHop(type_filter="none"),
    "abl_true_type": TwoHop(type_filter="gold"),
    "abl_same_lang_neighbours": TwoHop(neighbour_lang="same"),
    "abl_other_lang_neighbours": TwoHop(neighbour_lang="other"),
    "abl_no_idf": TwoHop(idf=False),
    "abl_no_normalisation": TwoHop(normalise=False),
    "abl_no_dedup": TwoHop(dedup=False),
    "two_hop_bm25": TwoHop(hop2="bm25"),               # no keyword table: BM25 over article text
    **{f"abl_k{k}": TwoHop(k=k) for k in (1, 3, 5, 20)},
}


def article_vectors(articles) -> dict:
    """(article, lang) -> BGE-M3 vector of 'title. text', cached after the first run."""
    if not os.path.exists(ARTICLE_VECS):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-m3", device="cpu")
        model.max_seq_length = 512
        texts = (articles["title"] + ". " + articles["text"]).tolist()
        v = model.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=True)
        np.savez(ARTICLE_VECS, vecs=v, article=articles["article"].to_numpy(), lang=articles["lang"].to_numpy())
    z = np.load(ARTICLE_VECS, allow_pickle=True)
    return {(int(a), l): v for a, l, v in zip(z["article"], z["lang"], z["vecs"])}


def classifier(train_ids, labels, vecs):
    """The RQ1 winner (BGE-M3 + logistic regression), trained on the given questions."""
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0)
    clf.fit(np.stack([vecs[q] for q in train_ids]), labels.loc[train_ids, "problem_type"])
    return clf


def evaluate(name, queries, gold, rank_fn, rows_out) -> pd.DataFrame:
    """Per-question metrics for one method; rankings are kept for error analysis."""
    recs = []
    for q in queries.itertuples():
        ranking, neigh = rank_fn(q)
        rows_out.append({"method": name, "question_id": q.question_id, "lang": q.lang,
                         "gold": ";".join(map(str, sorted(gold.get(q.question_id, [])))),
                         "top10": ";".join(str(a) for a, _ in ranking[:10]), "neighbours": ";".join(neigh)})
        if q.question_id in gold:
            recs.append({"method": name, "question_id": q.question_id, "lang": q.lang,
                         **per_question(ranking, gold[q.question_id])})
    return pd.DataFrame(recs)


def summarise(per_q: pd.DataFrame, setname: str) -> pd.DataFrame:
    rows = []
    for (method, lang), g in [((m, "all"), g) for m, g in per_q.groupby("method")] + \
                             list(per_q.groupby(["method", "lang"])):
        row = {"set": setname, "method": method, "lang": lang, "n": len(g)}
        for m in REPORT:
            lo, hi = bootstrap_ci(g[m])
            row[m], row[m + "_lo"], row[m + "_hi"] = round(g[m].mean(), 3), round(lo, 3), round(hi, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def significance(per_q: pd.DataFrame, setname: str) -> pd.DataFrame:
    """Every method against the main method on the same questions, Holm-corrected per metric."""
    base = per_q[per_q["method"] == MAIN].set_index("question_id")
    rows = []
    for method, g in per_q.groupby("method"):
        if method == MAIN:
            continue
        g = g.set_index("question_id").loc[base.index]
        only_other, only_main, p_mc = mcnemar(g["hit@3"], base["hit@3"])
        row = {"set": setname, "method": method, "vs": MAIN, "n": len(g),
               "hit@3_only_this": only_other, "hit@3_only_main": only_main, "mcnemar_p_hit@3": p_mc}
        for m in ("hit@3", "mrr", "ndcg@10"):
            row[f"diff_{m}"] = round(g[m].mean() - base[m].mean(), 3)
            row[f"p_{m}"] = paired_permutation(g[m], base[m])
        rows.append(row)
    sig = pd.DataFrame(rows)
    for m in ("hit@3", "mrr", "ndcg@10"):
        sig[f"p_{m}_holm"] = [round(x, 4) for x in holm(sig[f"p_{m}"].tolist())]
    return sig


def load_llm() -> dict:
    """HyDE answers and parsed article picks per question, if the Colab output is present."""
    out = {"hyde": {}, "picks": {}}
    if not os.path.exists(LLM_FILE):
        return out
    for line in open(LLM_FILE, encoding="utf-8"):
        r = json.loads(line)
        if r["task"] == "hyde":
            out["hyde"][r["question_id"]] = r["output"]
        elif r["task"] == "picks":
            nums = []
            for n in re.findall(r"\d+", r["output"]):
                if 1 <= int(n) <= 74 and int(n) not in nums:
                    nums.append(int(n))
            out["picks"][r["question_id"]] = nums[:5]
    return out


def hyde_vectors(hyde: dict) -> dict:
    """BGE-M3 vectors of the HyDE answers (computed on CPU once, then cached)."""
    ids = sorted(hyde)
    if os.path.exists(HYDE_VECS):
        z = np.load(HYDE_VECS, allow_pickle=True)
        if set(z["ids"]) >= set(ids):
            return dict(zip(z["ids"], z["vecs"]))
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    model.max_seq_length = 512
    v = model.encode([hyde[q] for q in ids], batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    np.savez(HYDE_VECS, ids=np.array(ids), vecs=v)
    return dict(zip(ids, v))


def load_rerank() -> dict:
    """question_id -> {article: cross-encoder score}, if rerank.py has run."""
    if not os.path.exists(RERANK_FILE):
        return {}
    r = pd.read_csv(RERANK_FILE, dtype={"question_id": str})
    return {q: dict(zip(g["article"].astype(int), g["score"])) for q, g in r.groupby("question_id")}


def phase3_methods(bridge, bm25, dense, vecs, ptype, llm, hyde_vecs, rerank) -> dict:
    """LLM and reranker baselines; each appears only when its inputs exist."""
    kw, idf = bridge.kw[True], bridge.idfs[(True, "qa_text")]
    lang_of = lambda q: q.lang if q.lang in ("ar", "en") else "en"  # noqa: E731
    hyde, picks, m = llm["hyde"], llm["picks"], {}

    def two_hop_rank(q):
        return bridge.rank(q.question_id, q.text, q.body, q.lang, vecs[q.question_id], ptype[q.question_id], TwoHop())

    if picks:
        m["llm_picks"] = lambda q: ([(a, 1.0 / i) for i, a in enumerate(picks.get(q.question_id, []), 1)], [])
    if hyde:
        h = lambda q: hyde.get(q.question_id, "")  # noqa: E731
        m["hyde_bm25"] = lambda q: (bm25[lang_of(q)].rank(q.text + " " + h(q)), [])
        m["hyde_keywords"] = lambda q: (kw.rank([kw.match(q.text), kw.match(h(q))], idf), [])
        def hyde_dense(q):
            v = vecs[q.question_id] + hyde_vecs.get(q.question_id, 0)
            return dense.rank(v / np.linalg.norm(v), lang_of(q)), []
        m["hyde_dense"] = hyde_dense
        def plus_hyde(q):
            rows = bridge.neighbours(q.question_id, vecs[q.question_id], q.body, q.lang, ptype[q.question_id], TwoHop())
            docs = [kw.match(q.text), kw.match(h(q))] + [bridge.matches[(True, "qa_text")][r] for r in rows]
            return kw.rank(docs, idf), [bridge.pool["question_id"].iat[r] for r in rows]
        m["two_hop_plus_hyde"] = plus_hyde
    if rerank:
        def by_reranker(q, ranking):
            s = rerank.get(q.question_id, {})
            top = [a for a, _ in ranking[:10]]
            return sorted(((a, s.get(a, -1e9)) for a in top), key=lambda x: -x[1])
        m["rerank_hybrid"] = lambda q: (by_reranker(q, rrf(bm25[lang_of(q)].rank(q.text),
                                                           dense.rank(vecs[q.question_id], lang_of(q)))), [])
        m["rerank_two_hop"] = lambda q: (by_reranker(q, two_hop_rank(q)[0]), [])
        m["rerank_pooled"] = lambda q: (sorted(rerank.get(q.question_id, {}).items(), key=lambda x: -x[1]), [])
    return m


def run_set(setname, queries, gold, bridge, ptype, true_type, bm25, dense, vecs, rankings, type_map, extra=None):
    """All baselines and ablations on one evaluation set."""
    def two_hop(s):
        return lambda q: bridge.rank(q.question_id, q.text, q.body, q.lang, vecs[q.question_id],
                                     true_type[q.question_id] if s.type_filter == "gold" else ptype[q.question_id], s)
    lang_of = lambda q: q.lang if q.lang in ("ar", "en") else "en"  # noqa: E731
    methods = {
        "keywords_one_hop": two_hop(TwoHop(k=0)),
        # no search at all: the classifier's type -> that type's mapped articles. With type-map
        # gold this shows how much of any score comes from predicting the type alone.
        "type_map_predicted": lambda q: ([(a, 1.0) for a in sorted(type_map.get(ptype[q.question_id], []))], []),
        "bm25": lambda q: (bm25[lang_of(q)].rank(q.text), []),
        "dense": lambda q: (dense.rank(vecs[q.question_id], lang_of(q)), []),
        "hybrid_bm25_dense": lambda q: (rrf(bm25[lang_of(q)].rank(q.text), dense.rank(vecs[q.question_id], lang_of(q))), []),
        **{name: two_hop(s) for name, s in ABLATIONS.items()},
        **(extra or {}),
    }
    per_q = []
    for name, fn in methods.items():
        t = time.time()
        per_q.append(evaluate(name, queries, gold, fn, rankings))
        print(f"  {setname:5s} {name:28s} {time.time() - t:5.1f}s  hit@3 {per_q[-1]['hit@3'].mean():.3f}")
    return pd.concat(per_q, ignore_index=True)


def pool_size(queries, gold, bridge, ptype, vecs, setname, seeds=5) -> pd.DataFrame:
    """Hop-1 pool size ablation: random 25/50/75% subsets of the pool, 5 seeds each."""
    rows = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        for seed in range(seeds if frac < 1 else 1):
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(len(bridge.pool), int(round(frac * len(bridge.pool))), replace=False))
            sub = bridge.restrict(keep)
            recs = [per_question(sub.rank(q.question_id, q.text, q.body, q.lang, vecs[q.question_id],
                                          ptype[q.question_id], TwoHop())[0], gold[q.question_id])
                    for q in queries.itertuples() if q.question_id in gold]
            df = pd.DataFrame(recs)
            rows.append({"set": setname, "pool_fraction": frac, "pool_size": len(keep), "seed": seed,
                         **{m: round(df[m].mean(), 3) for m in ("hit@3", "mrr", "ndcg@10")}})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    questions, articles = data.load_questions(), data.load_articles()
    keywords, vecs = data.read(data.KEYWORDS), data.load_vectors()
    type_map = data.load_type_map()
    labels, test_ids = data.load_labels()
    labels = labels[labels.index.isin(questions.index)]
    bm25 = {lang: BM25(articles, lang) for lang in ("ar", "en")}
    dense = Dense(article_vectors(articles))
    llm = load_llm()
    hyde_vecs = hyde_vectors(llm["hyde"]) if llm["hyde"] else {}
    rerank = load_rerank()
    print(f"phase 3: {len(llm['hyde'])} HyDE answers, {len(llm['picks'])} LLM picks, "
          f"{len(rerank)} reranked questions")

    def as_queries(ids):
        q = questions.loc[list(ids)].copy()
        q["lang"] = labels.loc[q.index, "lang"] if set(q.index) <= set(labels.index) else q["lang"]
        q["problem_type"] = labels.loc[q.index, "problem_type"]
        q["body"] = q["question"]
        return q

    train_ids = [q for q in labels.index if q not in test_ids]
    pool_cols = ["question_id", "lang", "title", "question", "qa_text"]

    # ---- test set: pool = training questions only; types predicted by a classifier trained on them
    test_q = as_queries(sorted(test_ids & set(labels.index)))
    clf = classifier(train_ids, labels, vecs)
    ptype_test = dict(zip(test_q.index, clf.predict(np.stack([vecs[q] for q in test_q.index]))))
    pool = questions.loc[train_ids, pool_cols].copy()
    pool["problem_type"] = labels.loc[train_ids, "problem_type"].to_numpy()
    print(f"test: {len(test_q)} questions, hop-1 pool {len(pool)} training Q&As")
    bridge = Bridge(pool.reset_index(drop=True), vecs, keywords, articles)
    gold_test, source = data.load_gold(test_q, type_map)
    print(f"gold: {source}; {len(gold_test)} scored test questions")
    rankings = []
    per_q = [run_set("test", test_q, gold_test, bridge, ptype_test, labels["problem_type"].to_dict(),
                     bm25, dense, vecs, rankings, type_map,
                     phase3_methods(bridge, bm25, dense, vecs, ptype_test, llm, hyde_vecs, rerank))]
    pools = [pool_size(test_q, gold_test, bridge, ptype_test, vecs, "test")]

    # expanded pool: every answered question outside the test set (types: silver, else predicted)
    extra = [q for q in questions.index if q not in test_ids and q not in labels.index and q in vecs]
    big = questions.loc[train_ids + extra, pool_cols].copy()
    big["problem_type"] = list(labels.loc[train_ids, "problem_type"]) + \
        list(clf.predict(np.stack([vecs[q] for q in extra])))
    big_bridge = Bridge(big.reset_index(drop=True), vecs, keywords, articles)
    exp_rows = []
    per_q.append(evaluate("two_hop_expanded_pool", test_q, gold_test,
                          lambda q: big_bridge.rank(q.question_id, q.text, q.body, q.lang, vecs[q.question_id],
                                                    ptype_test[q.question_id], TwoHop()), exp_rows))
    rankings += exp_rows
    print(f"  test  two_hop_expanded_pool (pool {len(big)})  hit@3 {per_q[-1]['hit@3'].mean():.3f}")
    test_all = pd.concat(per_q, ignore_index=True)
    pd.DataFrame(rankings).to_csv(f"{OUT}/rankings_test.csv", index=False, encoding="utf-8-sig")

    # ---- leave-one-out on all labelled questions (silver types; secondary, larger)
    loo_q = as_queries(labels.index)
    loo_type = dict(zip(labels.index, cross_val_predict(
        LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0),
        np.stack([vecs[q] for q in labels.index]), labels["problem_type"], cv=5)))
    loo_pool = questions.loc[labels.index, pool_cols].copy()
    loo_pool["problem_type"] = labels["problem_type"].to_numpy()
    loo_bridge = Bridge(loo_pool.reset_index(drop=True), vecs, keywords, articles)
    gold_loo = {q: type_map[t] for q, t in labels["problem_type"].items() if t in type_map}
    print(f"loo: {len(loo_q)} questions, {len(gold_loo)} scored (silver types, type-map gold)")
    loo_rankings = []
    loo_all = run_set("loo", loo_q, gold_loo, loo_bridge, loo_type, labels["problem_type"].to_dict(),
                      bm25, dense, vecs, loo_rankings, type_map,
                      phase3_methods(loo_bridge, bm25, dense, vecs, loo_type, llm, hyde_vecs, {}))
    pd.DataFrame(loo_rankings).to_csv(f"{OUT}/rankings_loo.csv", index=False, encoding="utf-8-sig")
    pools.append(pool_size(loo_q, gold_loo, loo_bridge, loo_type, vecs, "loo"))

    # ---- tables
    main_tab = pd.concat([summarise(test_all, "test"), summarise(loo_all, "loo")], ignore_index=True)
    sig = pd.concat([significance(test_all, "test"), significance(loo_all, "loo")], ignore_index=True)
    pools = pd.concat(pools, ignore_index=True)
    main_tab.to_csv(f"{OUT}/retrieval_main.csv", index=False)
    sig.to_csv(f"{OUT}/significance.csv", index=False)
    pools.to_csv(f"{OUT}/pool_size.csv", index=False)
    write_summary(main_tab, sig, pools, source)
    print(f"\nwritten to {OUT}/")


def write_summary(main_tab, sig, pools, source):
    order = ["type_map_predicted", "keywords_one_hop", "bm25", "llm_picks", "hyde_bm25", "hyde_dense",
             "hyde_keywords", "rerank_hybrid", "rerank_pooled", "dense", "hybrid_bm25_dense", "two_hop", "two_hop_plus_hyde", "rerank_two_hop", "two_hop_bm25",
             "two_hop_expanded_pool"]
    lines = ["# Statute retrieval: baselines and ablations", "",
             f"Gold articles: {source}.", "",
             "Values: mean (95% bootstrap CI). Significance: paired permutation test against `two_hop`, Holm-corrected.", ""]
    for setname in ("test", "loo"):
        t = main_tab[(main_tab["set"] == setname) & (main_tab["lang"] == "all")].set_index("method")
        s = sig[sig["set"] == setname].set_index("method")
        n = int(t["n"].iloc[0])
        lines += [f"## {setname} set (n = {n} scored questions)", "",
                  "| Method | hit@1 | hit@3 | MRR | nDCG@10 | Δ hit@3 vs two_hop (Holm p) |", "|---|---|---|---|---|---|"]
        rest = [m for m in t.index if m not in order]
        for m in [x for x in order if x in t.index] + sorted(rest):
            r = t.loc[m]
            cell = lambda k: f"{r[k]:.3f} ({r[k + '_lo']:.2f}–{r[k + '_hi']:.2f})"  # noqa: E731
            d = "–" if m == MAIN else f"{s.loc[m, 'diff_hit@3']:+.3f} ({s.loc[m, 'p_hit@3_holm']:.4f})"
            lines.append(f"| {m} | {cell('hit@1')} | {cell('hit@3')} | {cell('mrr')} | {cell('ndcg@10')} | {d} |")
        lines.append("")
        bylang = main_tab[(main_tab["set"] == setname) & (main_tab["lang"] != "all") &
                          main_tab["method"].isin(order)].pivot(index="method", columns="lang", values="hit@3")
        lines += ["hit@3 by language:", "", bylang.reindex([m for m in order if m in bylang.index]).to_markdown(), ""]
    agg = pools.groupby(["set", "pool_fraction"])[["pool_size", "hit@3", "mrr", "ndcg@10"]].mean().round(3)
    lines += ["## Hop-1 pool size (mean over 5 random subsets)", "", agg.to_markdown(), ""]
    open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main()
