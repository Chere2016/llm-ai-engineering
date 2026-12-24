"""Download a small part of SQuAD v2 into data/ (not in git): 2,000 training and 300 test examples.

SQuAD v2 (Rajpurkar, Jia and Liang, 2018; licence CC BY-SA 4.0) has a Wikipedia passage, a question,
and the answer copied from the passage. About a third of the questions have NO answer in their passage:
exactly the case where a RAG model must say "I don't know".
The rows are read through Hugging Face's free datasets-server API, so the full dataset isn't downloaded.

Run it with:  uv run python get_data.py
"""

import json
import random
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=rajpurkar/squad_v2"
    "&config=squad_v2&split={split}&offset={offset}&length={length}"
)
SIZES = {"train": (130_319, 40, 50), "validation": (11_873, 10, 30)}  # rows in split, pages, rows per page


def fetch(split, offset, length, tries=5):
    """`length` rows of a split starting at `offset`. Retries if the connection fails."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(
                URL.format(split=split, offset=offset, length=length), timeout=30
            ) as r:
                return [row["row"] for row in json.load(r)["rows"]]
        except OSError as error:
            print(f"  {error}; trying again")
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("could not reach the Hugging Face datasets server")


def simplify(row):
    """Keep what we need. answer = the first reference answer, or None if the passage doesn't hold one."""
    answers = row["answers"]["text"]
    return {
        "id": row["id"],
        "title": row["title"],
        "context": row["context"],
        "question": row["question"],
        "answer": answers[0] if answers else None,
        "all_answers": sorted(set(answers)),  # several people wrote answers; any of them counts as right
    }


def main():
    random.seed(0)
    (LAB / "data").mkdir(exist_ok=True)
    for split, (total, pages, per_page) in SIZES.items():
        # SQuAD is sorted by article, so we read pages from many random places to get many different topics
        offsets = sorted(random.sample(range(0, total - per_page, per_page), pages))
        rows = [simplify(r) for offset in offsets for r in fetch(split, offset, per_page)]
        name = "train" if split == "train" else "test"
        with open(LAB / "data" / f"{name}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        unanswerable = sum(r["answer"] is None for r in rows)
        topics = len({r["title"] for r in rows})
        print(f"{name}: {len(rows)} examples from {topics} articles, {unanswerable} without an answer")


if __name__ == "__main__":
    main()
