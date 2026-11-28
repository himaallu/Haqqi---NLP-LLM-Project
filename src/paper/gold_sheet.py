"""
Gold-labelling sheet: for each test question, which articles of Decree-Law 33/2021 apply?

Usage (from the repo root):
    python src/paper/gold_sheet.py export   # writes data/gold/gold_to_label.xlsx
    python src/paper/gold_sheet.py import   # reads it back into data/gold/gold_articles.csv
    python src/paper/gold_sheet.py import data/gold/gold_lawyer.xlsx --annotator lawyer

Export lists, for every test question, up to ~15 SUGGESTED articles pooled from
several sources so no single method is favoured: articles the lawyers cited in
their answers, and the top 5 of the two-hop, dense and BM25 retrievers
(results/paper/rankings_test.csv, from run_retrieval.py). Suggestions are shown
in article order with no source, to avoid anchoring on any one method. The
annotator may add ANY article, suggested or not, or mark that none applies.

Import keeps rows with at least one article (or "none") and writes
question_id, articles ("51;53"), annotator. Two annotators -> two files; compare
them with agreement.py (to come) before merging.
"""
import argparse
import json
import os
import re
import sys

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.paper import data  # noqa: E402

SHEET = "data/gold/gold_to_label.xlsx"
OUT = "data/gold/gold_articles.csv"
RANKINGS = "results/paper/rankings_test.csv"
SOURCES = ("two_hop", "dense", "bm25")
CITE = re.compile(r"(?:article|art\.?|المادة|مادة|للمادة|بالمادة)\s*\(?\s*(\d{1,3})", re.I)
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
GUIDE = """How to label

For each question, decide which articles of Federal Decree-Law No. 33 of 2021 a lawyer
would rely on to answer it. Read the question, then the suggested articles (column E).

- Write the article numbers in column F, separated by semicolons, e.g. 51; 53
- You may add ANY article, even if it is not suggested (all 74 are in the 'articles' sheet).
- Include only articles that directly answer the worker's problem, not general ones
  (e.g. Article 1 Definitions) unless the question is about them.
- If no article of this law applies (e.g. a domestic worker, a criminal matter, another law),
  write: none
- Use column G for your confidence (high / medium / low) and column H for notes.

Suggestions come from several different methods and the lawyers' own answers, mixed and
sorted by article number, so they do not favour any one method. They may be wrong.
"""


def lawyer_cited(answers: list) -> set:
    nums = {int(n) for n in CITE.findall(" ".join(answers).translate(AR_DIGITS))}
    return {n for n in nums if 1 <= n <= 74}


def export():
    questions, articles = data.load_questions(), data.load_articles()
    labels, test_ids = data.load_labels()
    titles = articles[articles["lang"] == "en"].set_index("article")["title"].to_dict()
    # articles the law leaves untitled get the descriptive title from the keyword table
    kw_titles = data.read(data.KEYWORDS).set_index("article")["title_en"].to_dict()
    titles = {a: t or kw_titles.get(str(a), "") for a, t in titles.items()}
    titles_ar = articles[articles["lang"] == "ar"].set_index("article")["title"].to_dict()
    ranks = pd.read_csv(RANKINGS, dtype=str, keep_default_na=False) if os.path.exists(RANKINGS) else pd.DataFrame()

    ids = sorted(test_ids & set(questions.index))
    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    ws.append(["n", "question_id", "lang", "question", "suggested articles", "gold_articles",
               "confidence", "notes"])
    for n, qid in enumerate(ids, 1):
        q = questions.loc[qid]
        sugg = set(lawyer_cited(q["answers"]))
        for src in SOURCES:
            r = ranks[(ranks.get("method") == src) & (ranks.get("question_id") == qid)] if len(ranks) else []
            if len(r):
                sugg |= {int(a) for a in r.iloc[0]["top10"].split(";")[:5] if a}
        lines = "\n".join(f"{a}: {titles.get(a, '')}" for a in sorted(sugg))
        ws.append([n, qid, labels.loc[qid, "lang"] if qid in labels.index else q["lang"], q["text"], lines, "", "", ""])

    widths = {"A": 5, "B": 10, "C": 6, "D": 70, "E": 45, "F": 16, "G": 12, "H": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    fill = PatternFill("solid", fgColor="FFF2CC")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        rtl = row[2].value == "ar"
        row[3].alignment = Alignment(wrap_text=True, vertical="top", horizontal="right" if rtl else "left",
                                     readingOrder=2 if rtl else 1)
        row[4].alignment = Alignment(wrap_text=True, vertical="top")
        for cell in row[5:]:
            cell.fill, cell.alignment = fill, Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "F2"

    arts = wb.create_sheet("articles")
    arts.append(["article", "title (English)", "title (Arabic)"])
    for a in sorted(titles):
        arts.append([a, titles[a], titles_ar.get(a, "")])
    arts.column_dimensions["B"].width, arts.column_dimensions["C"].width = 60, 50
    guide = wb.create_sheet("guide")
    guide.column_dimensions["A"].width = 110
    for line in GUIDE.splitlines():
        guide.append([line])

    os.makedirs(os.path.dirname(SHEET), exist_ok=True)
    wb.save(SHEET)
    print(f"Wrote {SHEET}: {len(ids)} questions")


def import_sheet(path: str = SHEET, annotator: str = "author"):
    rows = list(load_workbook(path, read_only=True)["label"].values)
    df = pd.DataFrame(rows[1:], columns=rows[0]).fillna("").astype(str)
    df["question_id"] = df["question_id"].str.removesuffix(".0")
    out, skipped = [], []
    for r in df.itertuples():
        raw = r.gold_articles.strip().lower()
        if raw == "none":
            out.append({"question_id": r.question_id, "articles": "", "none_applies": "yes"})
            continue
        nums = sorted({int(x) for x in re.findall(r"\d+", raw) if 1 <= int(x) <= 74})
        if nums:
            out.append({"question_id": r.question_id, "articles": ";".join(map(str, nums)), "none_applies": ""})
        else:
            skipped.append(r.n)
    res = pd.DataFrame(out).assign(annotator=annotator)
    dest = OUT if annotator == "author" else OUT.replace(".csv", f"_{annotator}.csv")
    res.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"Saved {len(res)} labelled questions to {dest}" + (f"; skipped (empty): n = {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import"])
    ap.add_argument("path", nargs="?", default=SHEET)
    ap.add_argument("--annotator", default="author")
    a = ap.parse_args()
    export() if a.cmd == "export" else import_sheet(a.path, a.annotator)
