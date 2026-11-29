"""
Build notebooks/paper_phase3_llm.ipynb: the GPU half of Phase 3, run in Google Colab.

Usage (from the repo root):
    python src/paper/make_phase3_notebook.py

The notebook is self-contained: the 451 labelled questions (test + leave-one-out sets)
and the 74 article titles are embedded, so nothing has to be uploaded. On a Colab GPU
it runs Qwen3-8B for two baselines and writes one JSONL file to download:
  hyde   the LLM writes the answer a UAE labour lawyer would give (HyDE); that text is
         then searched locally exactly like the lawyers' answers in two-hop retrieval
  picks  the LLM sees the question and the 74 article titles and returns up to 5 articles
Put the downloaded file at results/paper/llm/qwen3-8b.jsonl and re-run run_retrieval.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.paper import data  # noqa: E402

OUT = "notebooks/paper_phase3_llm.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def main():
    questions, articles = data.load_questions(), data.load_articles()
    labels, _ = data.load_labels()
    labels = labels[labels.index.isin(questions.index)]
    qs = [{"question_id": q, "lang": labels.loc[q, "lang"], "text": questions.loc[q, "text"]} for q in labels.index]
    kw_titles = data.read(data.KEYWORDS).set_index("article")["title_en"].to_dict()
    en = articles[articles["lang"] == "en"].set_index("article")["title"].to_dict()
    ar = articles[articles["lang"] == "ar"].set_index("article")["title"].to_dict()
    titles = [{"article": a, "en": en.get(a) or kw_titles.get(str(a), ""), "ar": ar.get(a, "")} for a in sorted(en)]

    cells = [
        md("# Haqqi paper, Phase 3: LLM baselines (Qwen3-8B)\n\n"
           "Runs two LLM baselines for statute retrieval on the 451 labelled questions:\n\n"
           "* **HyDE**: the LLM writes the answer a UAE labour lawyer would give; that text is searched "
           "later exactly like the real lawyers' answers in two-hop retrieval.\n"
           "* **LLM picks**: the LLM sees the question and the 74 article titles and chooses up to 5.\n\n"
           "**How to run:** Runtime → Change runtime type → **A100** (or L4) → Runtime → **Run all**. "
           "On a smaller GPU (T4) it falls back to 4-bit automatically, which is slower and slightly less "
           "faithful to the full model; A100 is recommended. "
           "About 20–30 minutes on an A100. Results are saved to Google Drive as they are made, so after a "
           "disconnect just Run all again. At the end, download `qwen3-8b.jsonl` and send it back."),
        code('!pip -q install -U "transformers>=4.57" accelerate bitsandbytes'),
        code('from google.colab import drive\n'
             'drive.mount("/content/drive")\n'
             'import os, json, re\n'
             'OUT_DIR = "/content/drive/MyDrive/haqqi_paper"\n'
             'os.makedirs(OUT_DIR, exist_ok=True)\n'
             'OUT = f"{OUT_DIR}/qwen3-8b.jsonl"\n'
             'done = set()\n'
             'if os.path.exists(OUT):\n'
             '    for line in open(OUT, encoding="utf-8"):\n'
             '        r = json.loads(line); done.add((r["task"], r["question_id"]))\n'
             'print(len(done), "outputs already saved")'),
        md("## Data (embedded: 451 questions, 74 article titles)"),
        code("QUESTIONS = " + json.dumps(qs, ensure_ascii=False) + "\n"
             "TITLES = " + json.dumps(titles, ensure_ascii=False) + "\n"
             'print(len(QUESTIONS), "questions,", len(TITLES), "articles")'),
        md("## Model"),
        code('import torch\n'
             'from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n'
             'NAME = "Qwen/Qwen3-8B"\n'
             'gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n'
             'BIG_GPU = gpu_gb >= 20          # A100 / L4: full bfloat16; smaller (T4): 4-bit\n'
             'print(torch.cuda.get_device_name(0), f"{gpu_gb:.0f} GB ->", "bfloat16" if BIG_GPU else "4-bit (slower; A100 recommended)")\n'
             'tok = AutoTokenizer.from_pretrained(NAME, padding_side="left")\n'
             'if BIG_GPU:\n'
             '    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, device_map="auto").eval()\n'
             'else:\n'
             '    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)\n'
             '    model = AutoModelForCausalLM.from_pretrained(NAME, quantization_config=q4, device_map="auto").eval()\n'
             'BATCH = 16 if BIG_GPU else 4\n'
             '\n'
             'def generate(prompts, max_new_tokens):\n'
             '    """Greedy, thinking off, a batch at a time."""\n'
             '    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,\n'
             '                                     add_generation_prompt=True, enable_thinking=False) for p in prompts]\n'
             '    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)\n'
             '    with torch.no_grad():\n'
             '        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,\n'
             '                             pad_token_id=tok.pad_token_id or tok.eos_token_id)\n'
             '    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]\n'
             '\n'
             'def run(task, make_prompt, max_new_tokens, batch=None):\n'
             '    batch = batch or BATCH\n'
             '    todo = [q for q in QUESTIONS if (task, q["question_id"]) not in done]\n'
             '    print(task, len(todo), "to do")\n'
             '    for i in range(0, len(todo), batch):\n'
             '        chunk = todo[i:i + batch]\n'
             '        outs = generate([make_prompt(q) for q in chunk], max_new_tokens)\n'
             '        with open(OUT, "a", encoding="utf-8") as f:\n'
             '            for q, o in zip(chunk, outs):\n'
             '                f.write(json.dumps({"task": task, "question_id": q["question_id"], "output": o,\n'
             '                                    "precision": "bf16" if BIG_GPU else "4bit"},\n'
             '                                   ensure_ascii=False) + "\\n")\n'
             '                done.add((task, q["question_id"]))\n'
             '        print(f"  {min(i + batch, len(todo))}/{len(todo)}")'),
        md("## HyDE: a hypothetical lawyer answer"),
        code('def hyde_prompt(q):\n'
             '    lang = "Arabic" if q["lang"] == "ar" else "English"\n'
             '    return ("You are a UAE labour lawyer answering a question on a legal advice website. "\n'
             '            f"Answer in {lang} in at most 150 words, as a lawyer would, using the legal terms of "\n'
             '            "UAE Federal Decree-Law No. 33 of 2021 on the Regulation of Labour Relations and naming the "\n'
             '            "articles that apply.\\n\\n<question>\\n" + q["text"] + "\\n</question>")\n'
             'run("hyde", hyde_prompt, 300)'),
        md("## LLM picks: choose articles from the 74 titles"),
        code('ARTICLE_LIST = "\\n".join(f\'{t["article"]}: {t["en"]} / {t["ar"]}\' for t in TITLES)\n'
             'def picks_prompt(q):\n'
             '    return ("Below are the 74 articles of UAE Federal Decree-Law No. 33 of 2021 (number: title). "\n'
             '            "Which articles would a UAE labour lawyer rely on to answer the worker\'s question? "\n'
             '            "Answer with ONLY a JSON object of the form {\\"articles\\": [n1, n2, ...]} where n1, n2 are "\n'
             '            "up to 5 article numbers, most relevant first.\\n\\n<articles>\\n" + ARTICLE_LIST + "\\n</articles>\\n\\n"\n'
             '            "<question>\\n" + q["text"] + "\\n</question>")\n'
             'run("picks", picks_prompt, 60)'),
        md("## Check and download"),
        code('rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]\n'
             'from collections import Counter\n'
             'print(Counter(r["task"] for r in rows))\n'
             'bad = [r for r in rows if r["task"] == "picks" and not re.search(r"\\d", r["output"])]\n'
             'print(len(bad), "picks without any article number")\n'
             'print(rows[0]["output"][:400])\n'
             'from google.colab import files\n'
             'files.download(OUT)'),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Wrote {OUT}: {len(qs)} questions embedded")


if __name__ == "__main__":
    main()
