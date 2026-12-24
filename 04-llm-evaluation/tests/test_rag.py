"""Tests for the RAG pieces. A fake retriever and a fake Ollama: no model, GPU or server needed."""

import json

import pytest

from src import rag
from src.chunking import LAB, Chunk, is_hit, window_spans
from src.retrieval import reciprocal_rank_fusion, words


class FakeRetriever:
    """Returns two fixed chunks with fixed reranker scores."""

    def __init__(self, best_score):
        self.best_score = best_score

    def search(self, question, mode="hybrid+rerank", k=5):
        return [
            (Chunk("Dropout", 0, 40, "Google holds the patent for dropout."), self.best_score),
            (Chunk("Overfitting", 0, 30, "Overfitting means memorising."), 0.01),
        ]


def fake_chat(reply):
    """A stand-in for ollama.chat that streams `reply` in two pieces, with token counts at the end."""

    def chat(**request):
        fake_chat.request = request  # keep the request so the test can look at it
        half = len(reply) // 2
        yield {"message": {"content": reply[:half]}}
        yield {"message": {"content": reply[half:]}, "prompt_eval_count": 300, "eval_count": 12}

    return chat


def test_fusion_rewards_chunks_found_by_both_searches():
    # chunk 7 is second in both lists, chunk 1 is first in only one: being found by both wins
    assert reciprocal_rank_fusion([[1, 7, 3], [9, 7, 4]])[0] == 7


def test_fusion_uses_ranks_not_scores():
    assert reciprocal_rank_fusion([[5, 6]], k=60) == [5, 6]


def test_bm25_words_are_lowercase_without_stopwords():
    assert words("Who wrote the BERT paper in 2018?") == ["wrote", "bert", "paper", "2018"]


@pytest.mark.parametrize(
    ("text", "numbers"),
    [("Google [1].", [1]), ("A [2][4]. B [2].", [2, 4]), ("See [1, 3].", [1, 3]), ("No citation.", [])],
)
def test_citations_are_found(text, numbers):
    assert rag.cited_numbers(text) == numbers


def test_refusal_is_recognised_with_extra_words():
    assert rag.is_refusal("Sorry, I don't know based on these articles.")
    assert not rag.is_refusal("Google holds the patent [1].")


def test_prompt_numbers_the_sources_and_keeps_the_rules():
    messages = rag.build_messages("Who owns dropout?", FakeRetriever(0.9).search("x"))
    assert messages[0]["role"] == "system" and rag.REFUSAL in messages[0]["content"]
    assert "[1] (Dropout)" in messages[1]["content"] and "[2] (Overfitting)" in messages[1]["content"]


def test_low_score_is_refused_without_calling_the_model(monkeypatch):
    def must_not_run(**_):
        raise AssertionError("the model should not be called")

    monkeypatch.setattr(rag.ollama, "chat", must_not_run)
    result = rag.answer("Capital of Australia?", FakeRetriever(0.01))
    assert result.refused and result.gated and result.text == rag.REFUSAL


def test_answer_is_streamed_and_checked(monkeypatch):
    monkeypatch.setattr(rag.ollama, "chat", fake_chat("Google holds the patent [1]."))
    pieces = list(rag.ask("Who owns dropout?", FakeRetriever(0.9), stream=True))
    assert "".join(p for p in pieces if isinstance(p, str)) == "Google holds the patent [1]."
    result = pieces[-1]
    assert result.cited == [1] and not result.refused
    assert (result.input_tokens, result.output_tokens) == (300, 12)
    assert fake_chat.request["options"]["temperature"] == 0


def test_model_refusal_is_detected(monkeypatch):
    monkeypatch.setattr(rag.ollama, "chat", fake_chat(rag.REFUSAL))
    assert rag.answer("Who won in 2024?", FakeRetriever(0.4)).refused


def test_chunk_windows_and_hits():
    assert window_spans([(i, i + 1) for i in range(8)], size=4, overlap=1) == [(0, 4), (3, 7), (6, 8)]
    assert is_hit(Chunk("A", 50, 160, ""), "A", (100, 200))
    assert not is_hit(Chunk("B", 0, 500, ""), "A", (100, 200))


def test_question_files_are_complete():
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    outside = json.loads((LAB / "out_of_scope.json").read_text(encoding="utf-8"))
    assert len(questions) == 50 and len(outside) == 10
    for q in questions:
        # the key fact must be inside the answer sentence, or the answer check could never pass
        assert all(
            k.lower() in q["answer"].lower() for k in q["key"][:1]
        )  # the first key, if any, is in the answer
