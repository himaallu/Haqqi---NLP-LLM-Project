"""
Data for the research-paper retrieval experiments (Q&A-bridged statute retrieval).

Everything a retriever or the evaluation needs, loaded once:
  - questions: every scraped question with its lawyers' answers (998 answered)
  - articles:  the 74 articles of Decree-Law 33/2021 in Arabic and English
  - BGE-M3 question vectors (data/embeddings, computed by src/models/embed.py)
  - the test questions, their problem type and their gold articles
  - the hop-1 pool: answered questions the retriever may borrow lawyer words from

Gold articles come from data/gold/gold_articles.csv (one row per question,
labelled by hand, see src/paper/gold_sheet.py) when that file exists. Until then
the problem-type-to-article map (data/law/type_article_map.csv) stands in: every
question of a type gets that type's articles, and type "other" cannot be scored.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.common import DEV_SPLIT, EXCLUDE, PROBLEM_TYPES, SILVER, TEST_LABELS  # noqa: E402

CLEAN = "data/clean/questions_clean.csv"
ARTICLES = "data/law/articles.csv"
KEYWORDS = "data/law/article_keywords.csv"
TYPE_MAP = "data/law/type_article_map.csv"
GOLD = "data/gold/gold_articles.csv"
VECS, VEC_IDS = "data/embeddings/bge_m3.npy", "data/embeddings/bge_m3_ids.csv"


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def load_questions() -> pd.DataFrame:
    """Answered questions with title, question body, answers (list) and masked text."""
    q = read(CLEAN)
    q = q[q["n_answers"].astype(int) > 0].copy()
    q["answers"] = q["answers"].map(json.loads)
    q["text"] = q["text_masked"]                     # what the worker wrote (title + question, masked)
    q["qa_text"] = [" ".join([t, b, *a]) for t, b, a in zip(q["title"], q["question"], q["answers"])]
    return q.set_index("question_id", drop=False)


def load_articles() -> pd.DataFrame:
    a = read(ARTICLES)
    a["article"] = a["article"].astype(int)
    return a


def load_vectors() -> dict:
    """question_id -> unit-length BGE-M3 vector."""
    ids = pd.read_csv(VEC_IDS, dtype=str)["question_id"].tolist()
    return dict(zip(ids, np.load(VECS)))


def load_type_map() -> dict:
    """problem type -> set of article numbers (types without articles are left out)."""
    m = read(TYPE_MAP)
    m = m[m["article"].str.strip() != ""]
    return m.groupby("problem_type")["article"].apply(lambda s: {int(x) for x in s}).to_dict()


def load_labels() -> tuple[pd.DataFrame, set]:
    """Silver problem types for the 451 labelled questions, and the test question ids.
    For the test questions the author's blind labels replace the silver ones."""
    silver = read(SILVER)
    silver = silver[(silver["source"] == "legaladviceme") & ~silver["question_id"].isin(EXCLUDE)]
    labels = silver.set_index("question_id")[["lang", "problem_type"]].copy()
    test_ids = set(read(DEV_SPLIT)["question_id"])
    if os.path.exists(TEST_LABELS):
        human = read(TEST_LABELS).set_index("question_id")["problem_type"]
        human = human[human.isin(PROBLEM_TYPES)]
        labels.loc[labels.index.isin(human.index), "problem_type"] = human
    return labels, test_ids


def load_gold(test: pd.DataFrame, type_map: dict) -> tuple[dict, str]:
    """question_id -> set of gold articles, and where the gold came from.
    Per-question gold (hand-labelled) wins; otherwise the type map is used."""
    if os.path.exists(GOLD):
        g = read(GOLD)
        g = g[g["question_id"].isin(test.index)]
        gold = {r.question_id: {int(x) for x in r.articles.replace(",", ";").split(";") if x.strip()}
                for r in g.itertuples()}
        return {q: a for q, a in gold.items() if a}, "per-question gold labels"
    gold = {q: type_map[t] for q, t in test["problem_type"].items() if t in type_map}
    return gold, "type-to-article map (stand-in until per-question gold exists)"
