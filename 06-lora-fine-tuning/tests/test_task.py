"""Tests for the scoring and prompt code. Fast: no model is loaded."""

from src.task import REFUSAL, SYSTEM, f1, is_refusal, messages, normalize, score, summary, target

ANSWERABLE = {"context": "The Normans lived in Normandy.", "question": "Where?",
              "answer": "Normandy", "all_answers": ["Normandy", "in Normandy"]}  # fmt: skip
UNANSWERABLE = {
    "context": "The Normans lived in Normandy.",
    "question": "When?",
    "answer": None,
    "all_answers": [],
}


def test_normalize_removes_case_punctuation_and_articles():
    assert normalize("The  Normans.") == "normans"  # lower case, no "the", no dot, one space


def test_f1_partial_overlap():
    assert f1("the river Seine", "Seine") == 2 * (1 / 2) * 1 / (1 / 2 + 1)  # 1 of 2 words shared
    assert f1("Paris", "Rome") == 0.0


def test_exact_match_uses_any_reference_answer():
    assert score(ANSWERABLE, "in Normandy.") == {"exact": 1.0, "f1": 1.0}


def test_refusal_scores():
    assert score(UNANSWERABLE, "I don't know") == {"exact": 1.0, "f1": 1.0}  # right to refuse
    assert score(UNANSWERABLE, "1066") == {"exact": 0.0, "f1": 0.0}  # made-up answer
    assert score(ANSWERABLE, "I do not know") == {"exact": 0.0, "f1": 0.0}  # refused a real question


def test_is_refusal():
    assert is_refusal("I don't know.")
    assert not is_refusal("Normandy")


def test_target_and_messages():
    assert target(ANSWERABLE) == "Normandy"
    assert target(UNANSWERABLE) == REFUSAL
    chat = messages(ANSWERABLE)
    assert chat[0] == {"role": "system", "content": SYSTEM}
    assert "Passage: The Normans" in chat[1]["content"]
    assert chat[1]["content"].endswith("Question: Where?")


def test_summary_numbers():
    result = summary([ANSWERABLE, UNANSWERABLE], ["Normandy", "Normandy"])
    assert result["exact_match"] == 50.0  # one right, one made-up answer
    assert result["refused_when_no_answer"] == 0.0
    assert result["refused_when_answerable"] == 0.0
    assert result["average_words"] == 1.0
