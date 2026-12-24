"""Download 50 labelled Amazon reviews (25 positive, 25 negative) into data/reviews.csv (not in git).

The reviews come from amazon_polarity (Zhang, Zhao and LeCun, 2015; licence Apache 2.0) on Hugging Face,
read through its free "datasets-server" web API, so the full 400,000-review file isn't needed.
The label comes from the star rating: 1-2 stars = negative, 4-5 stars = positive.

Run it with:  uv run python get_data.py
"""

import json
import random
import time
import urllib.request
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parent
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=fancyzhx/amazon_polarity"
    "&config=amazon_polarity&split=test&offset={offset}&length=100"
)


def fetch(offset, tries=5):
    """100 reviews starting at offset. A timeout stops a frozen connection; on errors we wait and retry."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(URL.format(offset=offset), timeout=30) as answer:
                return [row["row"] for row in json.load(answer)["rows"]]
        except OSError as error:
            print(f"  {error}; trying again")
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("could not reach the Hugging Face datasets server")


def main():
    rows = fetch(0) + fetch(100)  # the first 200 reviews of the test split
    reviews = pd.DataFrame(rows)
    reviews["label"] = reviews["label"].map({0: "negative", 1: "positive"})
    reviews["id"] = range(len(reviews))
    # 25 of each label, chosen at random but the same every time (seed 0)
    random.seed(0)
    chosen = []
    for label in ["positive", "negative"]:
        chosen += random.sample(list(reviews.index[reviews["label"] == label]), 25)
    sample = reviews.loc[sorted(chosen), ["id", "label", "title", "content"]]
    (LAB / "data").mkdir(exist_ok=True)
    sample.to_csv(LAB / "data" / "reviews.csv", index=False)
    print(f"{len(sample)} reviews:", sample["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
