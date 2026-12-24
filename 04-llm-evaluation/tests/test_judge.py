"""Tests for the judge and the test set. A fake Gemini client: no key, network, GPU or model needed."""

import json
from types import SimpleNamespace

import pytest

from src import judge
from src.chunking import LAB
from src.pipeline import PROMPTS
from src.rag import REFUSAL

GOOD = {
    "unsupported_claims": [],
    "reasoning": "All claims are in source 1.",
    "faithful": True,
    "relevant": True,
    "correct": "partial",
}


def test_verdict_becomes_numbers():
    numbers = judge.scores(judge.Verdict(**GOOD))
    assert numbers == {"faithfulness": 1.0, "relevance": 1.0, "correctness": 0.5}


def test_verdict_rejects_unknown_grades():
    with pytest.raises(ValueError):
        judge.Verdict(**(GOOD | {"correct": "mostly"}))


def test_prompt_shows_everything_the_judge_needs():
    text = judge.judge_prompt("Q?", "the reference", ["first source", "second source"], "the answer")
    for part in ["Q?", "the reference", "[1] first source", "[2] second source", "the answer"]:
        assert part in text


def test_only_temporary_errors_are_retried():
    assert judge._is_temporary(SimpleNamespace(code=503))
    assert judge._is_temporary(TimeoutError())
    assert not judge._is_temporary(SimpleNamespace(code=400))


def test_retry_uses_the_servers_hint():
    assert judge._retry_wait(Exception("Please retry in 7.5s."), attempt=0) == 8.5
    assert judge._retry_wait(Exception("busy"), attempt=2) == 8


def test_gemini_judge_retries_then_parses(monkeypatch):
    class ServerBusy(Exception):
        code = 503

    calls = []

    def generate_content(**_):
        calls.append(1)
        if len(calls) == 1:
            raise ServerBusy("busy")
        return SimpleNamespace(text=json.dumps(GOOD))

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(judge, "_gemini", lambda: fake)
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)  # don't really wait in a test
    verdict = judge.judge_gemini("Q?", "ref", ["src"], "answer [1]")
    assert len(calls) == 2 and verdict.faithful and verdict.correct == "partial"


def test_both_prompts_keep_the_refusal_rule():
    assert all(REFUSAL in prompt for prompt in PROMPTS.values())
    assert PROMPTS["v1"] != PROMPTS["v2"]


def test_test_set_has_50_questions_with_references():
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 50
    assert sum(q["type"] == "explain" for q in questions) == 10
    assert all(len(q["reference"]) > 5 and q["question"].endswith(("?", ".")) for q in questions)
