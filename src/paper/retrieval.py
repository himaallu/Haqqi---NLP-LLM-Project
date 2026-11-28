"""
Retrievers for statute retrieval: given a worker's question, rank the 74 articles.

Baselines (search the law directly with the worker's words):
  - keywords_one_hop: the hand-checked keyword table, matched in the question only
  - bm25:             classic BM25 over the article text (same language as the question)
  - dense:            BGE-M3 cosine between the question and each article
  - hybrid:           BM25 and dense combined by reciprocal rank fusion (RRF)

Q&A-bridged retrieval (the paper's method, "two hops"):
  hop 1  find the k most similar questions that lawyers have already answered
  hop 2  rank the articles using the worker's question PLUS those Q&As
         (by the keyword table, or by BM25 over the article text)

Every switch an ablation needs is a parameter of TwoHop, so one run = one setting.
A ranking is a list of (article, score), best first; articles with no evidence
are left out (they count as not retrieved).
"""
import difflib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from src.preprocess.preprocess import normalize_text

AR_PREFIX = "[وفبلك]{0,2}"     # attached Arabic prefixes: and / so / with / for / like
TOKEN = re.compile(r"\w+")


def plain_lower(text: str) -> str:
    """The 'no normalisation' ablation: lower-case and collapse spaces only."""
    return re.sub(r"\s+", " ", text.lower()).strip()


# ---------------------------------------------------------------- keyword table
class KeywordIndex:
    """The hand-checked bilingual keyword table: phrase -> article."""

    def __init__(self, keywords, normalise: bool = True):
        self.norm = normalize_text if normalise else plain_lower
        self.terms = []                                  # (article, compiled pattern)
        for r in keywords.itertuples():
            for col, prefix in (("keywords_en", ""), ("keywords_ar", AR_PREFIX)):
                for term in getattr(r, col).split(";"):
                    t = self.norm(term.strip())
                    if t:
                        self.terms.append((int(r.article), re.compile(r"(?<!\w)" + prefix + re.escape(t) + r"(?!\w)")))

    def match(self, text: str) -> set:
        """Indexes of the keywords found in a text."""
        t = self.norm(text)
        return {i for i, (_, p) in enumerate(self.terms) if p.search(t)}

    def idf(self, docs: list) -> dict:
        """idf = log(N / df) over a collection of matched-keyword sets (the Q&A pool)."""
        df = Counter(i for d in docs for i in d)
        n = max(len(docs), 1)
        return {i: math.log(n / df[i]) if df[i] else math.log(n) for i in range(len(self.terms))}

    def rank(self, docs: list, idf: dict | None) -> list:
        """Each keyword counts once per document; weight idf (or 1 without idf)."""
        score = defaultdict(float)
        for d in docs:
            for i in d:
                score[self.terms[i][0]] += idf[i] if idf else 1.0
        return sorted(score.items(), key=lambda x: (-x[1], x[0]))


# ---------------------------------------------------------------- BM25 over articles
AR_STEM = re.compile(r"^(?:وال|بال|كال|فال|لل|ال|و)(?=\w{3,})")


def tokens(text: str, stem: bool = True) -> list:
    """Normalised word tokens; light Arabic stemming strips a leading article/conjunction."""
    words = TOKEN.findall(normalize_text(text))
    return [AR_STEM.sub("", w) for w in words] if stem else words


class BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75) over one language's 74 articles."""

    def __init__(self, articles, lang: str, k1: float = 1.5, b: float = 0.75):
        a = articles[articles["lang"] == lang]
        self.ids = a["article"].tolist()
        self.docs = [Counter(tokens(t + " " + x)) for t, x in zip(a["title"], a["text"])]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = float(np.mean(self.len))
        n, df = len(self.docs), Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def rank(self, text: str) -> list:
        q = Counter(tokens(text))
        scores = []
        for art, d, L in zip(self.ids, self.docs, self.len):
            s = sum(self.idf[w] * qf * d[w] * (self.k1 + 1) / (d[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
                    for w, qf in q.items() if w in d)
            if s > 0:
                scores.append((art, s))
        return sorted(scores, key=lambda x: (-x[1], x[0]))


# ---------------------------------------------------------------- dense over articles
class Dense:
    """BGE-M3 cosine between the question vector and each article (same language)."""

    def __init__(self, article_vecs: dict):
        self.vecs = article_vecs                          # (article, lang) -> unit vector

    def rank(self, qvec, lang: str) -> list:
        s = [(a, float(v @ qvec)) for (a, l), v in self.vecs.items() if l == lang]
        return sorted(s, key=lambda x: (-x[1], x[0]))


def rrf(*rankings, k: int = 60) -> list:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over the rankings."""
    score = defaultdict(float)
    for r in rankings:
        for pos, (a, _) in enumerate(r, 1):
            score[a] += 1 / (k + pos)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


# ---------------------------------------------------------------- Q&A-bridged (two hops)
@dataclass
class TwoHop:
    """One setting of the Q&A-bridged retriever. Defaults = the method as in the class project."""
    k: int = 10                  # how many similar answered questions (hop 1)
    type_filter: str = "pred"    # "pred" (classifier's type), "gold" (true type) or "none"
    neighbour_text: str = "qa"   # "qa" (question + lawyer answers) or "question" (no answers)
    neighbour_lang: str = "any"  # "any", "same" or "other" language than the worker's question
    hop2: str = "keywords"       # "keywords" (the table) or "bm25" (article text, no table)
    idf: bool = True             # weight rare keywords more
    normalise: bool = True       # Arabic normalisation before keyword matching
    dedup: bool = True           # skip near-copies of the worker's question in hop 1


class Bridge:
    """Hop 1 search over a pool of answered questions, then hop 2 article ranking."""

    def __init__(self, pool, vecs, keywords, articles):
        self.pool = pool                                  # DataFrame: question_id, lang, question, qa_text, title, problem_type
        self.pool_vecs = np.stack([vecs[q] for q in pool["question_id"]])
        self.kw = {True: KeywordIndex(keywords, True), False: KeywordIndex(keywords, False)}
        self.bm25 = {lang: BM25(articles, lang) for lang in ("ar", "en")}
        # keyword matches of every pool document, both texts, both normalisations (computed once)
        self.matches, self.idfs = {}, {}
        for norm in (True, False):
            for field in ("qa_text", "question"):
                texts = pool[field] if field == "qa_text" else pool["title"] + " " + pool["question"]
                m = [self.kw[norm].match(t) for t in texts]
                self.matches[(norm, field)] = m
                self.idfs[(norm, field)] = self.kw[norm].idf(m)

    def restrict(self, rows) -> "Bridge":
        """The same bridge over a subset of the pool (pool-size ablation), reusing keyword matches."""
        sub = object.__new__(Bridge)
        sub.pool = self.pool.iloc[rows].reset_index(drop=True)
        sub.pool_vecs, sub.kw, sub.bm25 = self.pool_vecs[rows], self.kw, self.bm25
        sub.matches = {key: [m[r] for r in rows] for key, m in self.matches.items()}
        sub.idfs = {key: sub.kw[key[0]].idf(m) for key, m in sub.matches.items()}
        return sub

    def neighbours(self, qid, qvec, body, lang, ptype, s: TwoHop) -> list:
        """Hop 1: pool rows of the k most similar answered questions."""
        keep = np.ones(len(self.pool), bool)
        if s.type_filter != "none":
            keep &= (self.pool["problem_type"] == ptype).to_numpy()
        if s.neighbour_lang == "same":
            keep &= (self.pool["lang"] == lang).to_numpy()
        elif s.neighbour_lang == "other":
            keep &= (self.pool["lang"] != lang).to_numpy()
        idx = np.flatnonzero(keep)
        sims = self.pool_vecs[idx] @ qvec
        found = []
        for j in np.argsort(-sims):
            row = idx[j]
            if self.pool["question_id"].iat[row] == qid:
                continue                                   # never the question itself
            if s.dedup:
                if sims[j] >= 0.98:
                    continue                               # practically the same text
                m = difflib.SequenceMatcher(None, body, self.pool["question"].iat[row])
                if m.quick_ratio() >= 0.9 and m.ratio() >= 0.9:
                    continue                               # the same question posted again
            found.append(row)
            if len(found) == s.k:
                break
        return found

    def rank(self, qid, text, body, lang, qvec, ptype, s: TwoHop) -> tuple[list, list]:
        """(ranking, neighbour question ids) for one worker question."""
        rows = self.neighbours(qid, qvec, body, lang, ptype, s) if s.k > 0 else []
        field = "qa_text" if s.neighbour_text == "qa" else "question"
        if s.hop2 == "bm25":
            col = self.pool[field] if field == "qa_text" else self.pool["title"] + " " + self.pool["question"]
            expanded = " ".join([text] + [col.iat[r] for r in rows])
            ranking = self.bm25[lang if lang in ("ar", "en") else "en"].rank(expanded)
        else:
            docs = [self.kw[s.normalise].match(text)] + [self.matches[(s.normalise, field)][r] for r in rows]
            ranking = self.kw[s.normalise].rank(docs, self.idfs[(s.normalise, field)] if s.idf else None)
        return ranking, [self.pool["question_id"].iat[r] for r in rows]
