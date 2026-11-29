# Research paper: implementation plan

## The claim

> Lawyers' answers to similar questions bridge the gap between how workers describe
> their problems and how the law is written, in Arabic and English.

Working title: *Bridging the Vocabulary Gap: Finding the Law for Workers' Questions
Through Lawyer-Answered Q&A in Arabic and English*.

Method name: **Q&A-bridged retrieval** (two hops: worker question → similar
lawyer-answered questions → law articles).

## Research questions

| RQ | Question | Evidence |
|---|---|---|
| RQ1 | Does the bridge find the right articles more often than searching the law directly? | Two-hop vs BM25, dense, hybrid, keyword one-hop (now); HyDE, LLM-picks, reranker (GPU) |
| RQ2 | Which part of the bridge makes it work? | Ablations (below) |
| RQ3 | Does it work in both languages, and can one language help the other? | Results per language; same- vs other-language neighbours |
| RQ4 | Do better articles give workers better answers? | Lawyer rating of blinded LLM answers |

## Who does what

| Track | Owner |
|---|---|
| Gold labels: correct articles per question | Himasri (+ a UAE lawyer or law graduate) |
| Code, experiments, tables, figures | Claude, in `src/paper/` |
| Paper writing, related work, framing | Himasri, with Claude reviewing |

## Phases

### Phase 1: baselines and ablations on current data (CPU) — done (re-run with gold)

`python src/paper/run_retrieval.py` → `results/paper/`

- Baselines: keyword one-hop, BM25 over article text, dense (BGE-M3) over articles,
  hybrid BM25 + dense (reciprocal rank fusion).
- Main method: two-hop (keyword table), and two-hop with BM25 in hop 2 (no keyword table).
- Ablations: questions without answers; k = 1, 3, 5, 10, 20; no type filter; true type;
  same- / other-language neighbours; no IDF; no Arabic normalisation; no de-duplication;
  pool size 25–100% (5 seeds); expanded pool (all ~900 answered training questions).
- Metrics: hit@1/3/5, recall@3/10, MRR, nDCG@10; 95% bootstrap CIs; paired permutation
  tests and McNemar against two-hop, Holm-corrected.
- Two evaluation sets: `test` (91 blind-labelled, hop-1 pool = training only) and `loo`
  (451 labelled, leave-one-out, silver types: bigger but noisier).

Gold for now = the type-to-article map. Every number is re-computed automatically once
`data/gold/gold_articles.csv` exists.

**Phase 1 findings (type-map gold, `results/paper/summary.md`):**

- Two-hop beats every direct-search baseline: hit@3 0.976 vs BM25 0.643, hybrid 0.619,
  dense 0.429, keyword one-hop 0.405 (test, n = 42; all Holm p < 0.05). Same ranking on
  the larger leave-one-out set (0.855 vs 0.579–0.593, n = 221).
- **Caution, circularity:** with type-map gold, predicting the type and returning its
  mapped articles, with no search at all, already gets hit@3 0.881 (test) / 0.783 (loo),
  and the true-type ablation is perfect. Much of the two-hop score therefore comes from
  the type filter, not necessarily the lawyers' words. Per-question gold (Phase 2) is
  required before the main claim can be made.
- Ablations: k matters (k = 1 → 0.762, k = 10 → 0.976); removing the lawyer answers costs
  0.07 hit@3 (test) / 0.04 (loo); the keyword table matters (BM25 in hop 2: 0.738);
  normalisation and de-duplication change nothing; other-language neighbours hurt
  (0.786); the expanded pool (907 Q&As with predicted types) did not help (0.905).

**Phase 1 re-run with the author's per-question gold (75 scored test questions):**

- Two-hop hit@3 0.813 (0.72–0.89) vs hybrid 0.627, BM25 0.587, dense 0.547, keyword
  one-hop 0.533, type-only 0.493. Significant after Holm vs BM25, dense, keyword one-hop,
  type-only and two-hop-BM25; vs hybrid p = 0.12 after Holm (McNemar uncorrected p = 0.009).
- The circularity is gone: type-only drops from 0.881 to 0.493, so the two-hop gain is
  not just the type filter (true type 0.787, no type filter 0.773: the filter matters little).
- Both languages: Arabic 0.821, English 0.806 (baselines 0.44–0.72).
- Mixing languages in hop 1 helps: any-language 0.813 vs same-language 0.693
  (McNemar p = 0.004) vs other-language only 0.667.
- Removing the lawyer answers costs 0.05 (0.760, not significant): similar questions
  carry much of the bridge; a larger test set is needed to separate the two.
- Next: lawyer agreement on 30–50 questions; grow the test set (Phase 5) for power.

### Phase 2: gold labels per question — author labels done (91); lawyer agreement pending

1. `python src/paper/gold_sheet.py export` → `data/gold/gold_to_label.xlsx`
   (91 test questions; suggestions pooled from 4 sources, unattributed, in article order).
2. Label every question: which articles apply, or `none`. Note confidence.
3. A UAE lawyer / law graduate labels the same first 30–50 questions independently
   (`--annotator lawyer`), so agreement (Cohen's kappa / Krippendorff's alpha) can be reported.
4. Disagreements: the lawyer decides; record the final set.
5. `python src/paper/gold_sheet.py import` → `data/gold/gold_articles.csv`, then re-run Phase 1.

Target for the paper: ~300 test questions (≈150 Arabic, 150 English), all under the
current law. Phase 2b extends the sheet beyond the current 91 (new split; see Phase 5).

### Phase 3: LLM baselines and answers — in progress

How to run:
1. Reranker (CPU, here): `python src/paper/rerank.py` → `results/paper/rerank_scores.csv`.
2. LLM baselines (GPU, Colab): open `notebooks/paper_phase3_llm.ipynb` (self-contained,
   rebuilt by `python src/paper/make_phase3_notebook.py`), Run all on an A100, download
   `qwen3-8b.jsonl` → `results/paper/llm/qwen3-8b.jsonl`.
3. `python src/paper/run_retrieval.py` adds: llm_picks, hyde_bm25, hyde_dense,
   hyde_keywords (generated answer instead of real lawyer answers: the key comparison),
   two_hop_plus_hyde, rerank_hybrid, rerank_two_hop, rerank_pooled.

Reranker results (test, per-question gold, n = 75):
- rerank_hybrid 0.653 hit@3 (hybrid 0.627): a cross-encoder helps the strongest
  direct baseline only slightly; still below two-hop 0.813.
- rerank_pooled (reranker alone over all pooled candidates) 0.627.
- rerank_two_hop 0.720: re-ordering two-hop's articles with the reranker HURTS, mostly
  in Arabic (0.821 → 0.641; English 0.806 unchanged). The lawyer-answer evidence ranks
  articles better than a general cross-encoder reading the article text.

LLM baselines (Qwen3-8B, 4-bit on a T4; test n = 75 per-question gold / loo n = 221):
- **Key comparison:** hyde_keywords (same hop 2, ONE LLM-written answer instead of ten
  real lawyer answers) 0.613 vs two-hop 0.813 hit@3; Holm p = 0.031 (test), 0.0023 (loo).
  Real lawyer answers beat generated ones: direct support for the main claim.
- Other HyDE variants: hyde_bm25 0.693, hyde_dense 0.627 (test); 0.620 / 0.597 (loo).
- llm_picks (LLM chooses from the 74 titles): 0.653 test, 0.774 loo, the strongest
  baseline on loo, but low hit@1 (0.320 test) and below two-hop on MRR (Holm p ≤ 0.008).
- two_hop_plus_hyde: 0.827 test / 0.864 loo, a small, non-significant gain over two-hop.
- Hallucination: 54% of the article numbers cited in HyDE answers do not exist (> 74);
  231 of 451 answers cite at least one. LLM picks from the title list: 0 invented.

Original scope:

- HyDE: LLM writes a hypothetical lawyer answer, which is then searched (closest rival idea).
- LLM picks: the LLM sees the question and the 74 article titles and chooses.
- Reranker: bge-reranker-v2-m3 over the top 20 of the best retrievers.
- Answers (RQ4): Qwen3 + a 70B-class open model + one commercial model; conditions =
  question only / + Q&As / + articles from each retriever.

### Phase 4: human evaluation of answers (RQ4)

A lawyer rates ~100 answers per language, blinded to condition: legal correctness,
citation faithfulness, helpfulness, potential harm (1–5). Agreement on a shared subset.

### Phase 5: data release and robustness

- Re-split for the paper: balanced test set, current-law questions only, near-duplicate
  check across splits.
- Dataset card; check Legal Advice Middle East's terms (if text cannot be shared, release
  IDs, URLs, labels and scripts).
- Optional: CAMeL Tools morphology vs light normalisation; dialect identification.

### Phase 6: writing

ACL format, 8 pages + limitations + ethics. Target: NLLP workshop or ArabicNLP;
ACL/EMNLP Findings if Phases 2–4 are complete. Check current deadlines.

## Folder layout

```
src/paper/data.py           loading: questions, articles, vectors, labels, gold
src/paper/retrieval.py      BM25, dense, hybrid, keyword table, Q&A-bridged retriever
src/paper/metrics.py        metrics, bootstrap CIs, permutation / McNemar tests, Holm
src/paper/run_retrieval.py  Phase 1 experiments -> results/paper/
src/paper/gold_sheet.py     gold-label sheet export / import
data/gold/                  gold labels (per question)
results/paper/              tables, significance, rankings for error analysis
```
