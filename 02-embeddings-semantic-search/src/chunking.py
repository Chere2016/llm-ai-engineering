"""Cut long articles into overlapping chunks of a fixed number of tokens.

A chunk is stored as a pair of character positions (start, end) in its article, not as a copy of the
text. That makes it easy to check later whether a chunk contains the answer to a test question.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent.parent


@dataclass
class Chunk:
    """One piece of an article."""

    article: str  # title of the Wikipedia article it comes from
    start: int  # first character, counted from the start of the article
    end: int  # one past the last character
    text: str


def load_articles(path=LAB / "data" / "articles.jsonl"):
    """The articles from get_data.py as a dict: title -> text."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return {row["title"]: row["text"] for row in rows}


def window_spans(offsets, size, overlap):
    """Group token positions into windows of `size` tokens that share `overlap` tokens with the next one.

    offsets: (start, end) character positions of every token, in order.
    Returns (start, end) character positions of each window.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    step = size - overlap  # how far the window moves each time
    spans = []
    for first in range(0, len(offsets), step):
        tokens = offsets[first : first + size]
        spans.append((tokens[0][0], tokens[-1][1]))
        if first + size >= len(offsets):  # this window already reaches the last token
            break
    return spans


def chunk_article(title, text, tokenizer, size, overlap):
    """Cut one article into chunks of `size` tokens, counted with `tokenizer`."""
    # offset_mapping gives, for every token, where it starts and ends in the text
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    spans = window_spans(encoded["offset_mapping"], size, overlap)
    return [Chunk(title, start, end, text[start:end]) for start, end in spans]


def chunk_all(articles, tokenizer, size, overlap):
    """Chunks of every article, one long list."""
    chunks = []
    for title, text in articles.items():
        chunks += chunk_article(title, text, tokenizer, size, overlap)
    return chunks


def answer_span(articles, question):
    """Where the answer sentence of a test question is in its article: (start, end)."""
    text = articles[question["article"]]
    start = text.find(question["answer"])
    if start == -1:
        raise ValueError(f"answer not found in {question['article']}: {question['answer'][:50]}")
    return start, start + len(question["answer"])


def is_hit(chunk, article, span, min_share=0.5):
    """True if the chunk comes from the right article and holds at least half of the answer sentence."""
    if chunk.article != article:
        return False
    shared = min(chunk.end, span[1]) - max(chunk.start, span[0])  # characters in both
    return shared >= min_share * (span[1] - span[0])


def cosine_matrix(vectors):
    """Cosine similarity between every pair of rows, written out by hand.

    cosine(a, b) = (a · b) / (|a| × |b|): 1 = same direction, 0 = unrelated, -1 = opposite.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    lengths = np.sqrt((vectors**2).sum(axis=1, keepdims=True))  # |a| for every row
    unit = vectors / lengths  # every row now has length 1
    return unit @ unit.T  # dot products of unit vectors = cosines
