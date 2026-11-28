"""
Retrieval metrics and the statistics used to compare methods.

Per question (gold = set of correct articles, ranking = list of (article, score)):
  hit@k        1 if at least one gold article is in the top k, else 0
  recall@k     share of the gold articles found in the top k
  precision@k  share of the top k that are gold
  MRR          1 / position of the first gold article (0 if none is retrieved)
  nDCG@10      rewards gold articles more the higher they are ranked (1 = ideal order)

Across questions:
  mean with a 95% bootstrap confidence interval (questions resampled 2,000 times)
  paired comparison of two methods on the same questions: a sign-flip permutation
  test on the per-question differences, Holm-corrected when several are made, and
  for hit@k the exact McNemar test on questions that only one method gets right
"""
import numpy as np
from scipy.stats import binomtest

KS = (1, 3, 5, 10)


def per_question(ranking: list, gold: set) -> dict:
    ranked = [a for a, _ in ranking]
    out = {}
    for k in KS:
        top = ranked[:k]
        found = len(gold & set(top))
        out[f"hit@{k}"] = float(found > 0)
        out[f"recall@{k}"] = found / len(gold)
    out["precision@3"] = len(gold & set(ranked[:3])) / 3
    first = next((i for i, a in enumerate(ranked, 1) if a in gold), None)
    out["mrr"] = 1 / first if first else 0.0
    dcg = sum(1 / np.log2(i + 1) for i, a in enumerate(ranked[:10], 1) if a in gold)
    ideal = sum(1 / np.log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
    out["ndcg@10"] = dcg / ideal
    return out


def bootstrap_ci(values, n: int = 2000, seed: int = 42) -> tuple[float, float]:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation(a, b, n: int = 10000, seed: int = 42) -> float:
    """Two-sided p-value that methods a and b have the same mean on the same questions."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.any():
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


def mcnemar(hits_a, hits_b) -> tuple[int, int, float]:
    """(questions only a gets, questions only b gets, exact two-sided p)."""
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def holm(pvalues: list) -> list:
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj
