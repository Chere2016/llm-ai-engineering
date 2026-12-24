"""Tests for chunking, hit checking and cosine similarity. No model, GPU or internet needed."""

import json
import re

import numpy as np
import pytest

from src.chunking import LAB, Chunk, answer_span, chunk_article, cosine_matrix, is_hit, window_spans


def word_tokenizer(text, **_):
    """A stand-in for a real tokenizer: every word is one token, with its character positions."""
    return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


TEXT = " ".join(f"w{i}" for i in range(10))  # "w0 w1 ... w9": ten tokens


def test_windows_overlap_and_cover_the_whole_text():
    chunks = chunk_article("A", TEXT, word_tokenizer, size=4, overlap=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert chunks[0].start == 0 and chunks[-1].end == len(TEXT)  # nothing is lost at either end


def test_text_shorter_than_one_chunk_gives_one_chunk():
    assert [c.text for c in chunk_article("A", "w0 w1", word_tokenizer, size=4, overlap=1)] == ["w0 w1"]


def test_last_window_is_not_repeated():
    # 8 tokens, size 4, no overlap: exactly two windows, not a third one that is empty or repeated
    assert window_spans([(i, i + 1) for i in range(8)], size=4, overlap=0) == [(0, 4), (4, 8)]


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_bad_overlap_is_refused(overlap):
    with pytest.raises(ValueError):
        window_spans([(0, 1)], size=4, overlap=overlap)


def test_hit_needs_right_article_and_half_the_answer():
    span = (100, 200)
    assert is_hit(Chunk("A", 50, 160, ""), "A", span)  # holds 60% of the answer
    assert not is_hit(Chunk("A", 50, 140, ""), "A", span)  # only 40%
    assert not is_hit(Chunk("B", 0, 500, ""), "A", span)  # whole answer, but another article


def test_answer_span_finds_the_sentence():
    articles = {"A": "First sentence. The answer is here. Last."}
    start, end = answer_span(articles, {"article": "A", "answer": "The answer is here."})
    assert articles["A"][start:end] == "The answer is here."
    with pytest.raises(ValueError):
        answer_span(articles, {"article": "A", "answer": "not in the text"})


def test_cosine_by_hand_matches_known_values():
    sims = cosine_matrix([[1, 0], [0, 2], [3, 3], [-1, 0]])
    assert np.allclose(np.diag(sims), 1)  # every vector points the same way as itself
    assert sims[0, 1] == pytest.approx(0)  # at right angles: unrelated
    assert sims[0, 2] == pytest.approx(1 / np.sqrt(2))  # 45 degrees apart
    assert sims[0, 3] == pytest.approx(-1)  # opposite directions
    assert np.allclose(sims, sims.T)  # cosine(a, b) = cosine(b, a)


def test_questions_file_is_complete():
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 20
    for q in questions:
        assert q["question"].endswith("?") and q["article"] and len(q["answer"]) > 20
