"""Download 50 Wikipedia articles about machine learning into data/articles.jsonl (not in git).

The text comes from the Wikipedia API as plain text (no HTML). Each line of the file is one article:
title, revision id, link and text. The revision id says exactly which version was used, because
Wikipedia pages change over time. Wikipedia text is licensed CC BY-SA 4.0.

Run it with:  uv run python get_data.py
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent
API = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks every script to say who it is in the User-Agent header
HEADERS = {"User-Agent": "semantic-search-lab/1.0 (educational project)"}

TITLES = [
    # the basics
    "Machine learning", "Supervised learning", "Unsupervised learning", "Reinforcement learning",
    "Overfitting", "Cross-validation (statistics)", "Regularization (mathematics)", "Gradient descent",
    "Stochastic gradient descent", "Backpropagation",
    # classic models
    "Linear regression", "Logistic regression", "Naive Bayes classifier", "Support vector machine",
    "Decision tree learning", "Random forest", "Gradient boosting", "K-nearest neighbors algorithm",
    "K-means clustering", "Principal component analysis",
    # neural networks
    "Neural network (machine learning)", "Deep learning", "Convolutional neural network",
    "Recurrent neural network", "Long short-term memory", "Rectifier (neural networks)",
    "Batch normalization", "Dilution (neural networks)", "Autoencoder", "Transfer learning",
    # language models
    "Natural language processing", "Word embedding", "Word2vec", "Attention (machine learning)",
    "Transformer (deep learning architecture)", "BERT (language model)", "Generative pre-trained transformer",
    "Large language model", "Prompt engineering", "Retrieval-augmented generation",
    # vision, generation and safety
    "Computer vision", "Object detection", "Image segmentation", "Generative adversarial network",
    "Variational autoencoder", "Diffusion model", "Reinforcement learning from human feedback",
    "Hallucination (artificial intelligence)", "Q-learning", "Vector database",
]  # fmt: skip

# sections at the end that are lists of links, not explanations
CUT_AT = re.compile(
    r"\n==\s*(See also|References|Notes|Further reading|External links|Sources|Bibliography)\s*=="
)


def fetch(title, tries=8):
    """Plain text of one article and its revision id. Retries if the connection fails or we are too fast."""
    params = {
        "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
        "prop": "extracts|info", "explaintext": "1", "exsectionformat": "wiki", "titles": title,
    }  # fmt: skip
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=30) as answer:
                page = json.load(answer)["query"]["pages"][0]
            return page["title"], page["lastrevid"], page["extract"]
        except (OSError, KeyError) as error:
            # 429 = too many requests: the server says how many seconds to wait in "Retry-After"
            headers = getattr(error, "headers", None)
            wait = int(headers.get("Retry-After", 0)) if headers else 0
            wait = max(wait, 5 * 2**attempt)  # otherwise wait 5, 10, 20, ... seconds
            print(f"  {title}: {error}; waiting {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"could not download {title}")


def clean(text):
    """Remove the link-list sections at the end, empty headings and extra blank lines."""
    text = CUT_AT.split(text)[0]
    text = re.sub(r"\n=+[^=\n]+=+\n(?=\s*\n=)", "\n", text)  # a heading with nothing under it
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main():
    (LAB / "data").mkdir(exist_ok=True)
    path = LAB / "data" / "articles.jsonl"
    # keep articles from an earlier, interrupted run, so we only ask for the missing ones
    done = set()
    if path.exists():
        done = {json.loads(line)["asked_for"] for line in path.read_text(encoding="utf-8").splitlines()}
    with open(path, "a", encoding="utf-8") as out:
        for title in TITLES:
            if title in done:
                continue
            real_title, revision, text = fetch(title)
            text = clean(text)
            link = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(real_title.replace(" ", "_"))
            row = {"asked_for": title, "title": real_title, "revision": revision, "url": link, "text": text}
            out.write(json.dumps(row) + "\n")
            out.flush()  # save each article at once, in case the run stops
            print(f"{real_title:45} {len(text):>7,} characters")
            time.sleep(3)  # be polite to the Wikipedia servers


if __name__ == "__main__":
    main()
