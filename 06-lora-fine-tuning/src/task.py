"""The task, the prompt and the scores, shared by training, testing and the notebook.

Task: given a passage and a question, reply with the short answer copied from the passage,
or exactly "I don't know" when the passage doesn't contain it.
"""

import json
import re
import string
from collections import Counter
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen3-1.7B"
REFUSAL = "I don't know"

SYSTEM = (
    "Answer the question using only the passage. Reply with the shortest answer, copied from the passage "
    f"(usually a few words). If the passage does not contain the answer, reply exactly: {REFUSAL}"
)


def load(split):
    """data/train.jsonl or data/test.jsonl as a list of dicts."""
    path = LAB / "data" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def messages(example):
    """The chat messages for one example (without the answer)."""
    user = f"Passage: {example['context']}\n\nQuestion: {example['question']}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def target(example):
    """What the model should reply: the answer, or the refusal."""
    return example["answer"] if example["answer"] is not None else REFUSAL


def prompt_text(tokenizer, example):
    """The exact text the model sees before it answers. enable_thinking=False: Qwen3 answers directly,
    without a hidden "thinking" part (it adds an empty <think></think> block instead)."""
    return tokenizer.apply_chat_template(
        messages(example), add_generation_prompt=True, enable_thinking=False, tokenize=False
    )


# ---- scores (the official SQuAD way) ------------------------------------------------------------


def normalize(text):
    """Lower case, no punctuation, no "a/an/the", single spaces: so "The Normans." equals "normans"."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_refusal(text):
    return "don't know" in text.lower() or "do not know" in text.lower()


def f1(prediction, truth):
    """Word overlap between prediction and truth: 1 = same words, 0 = no shared word."""
    pred, true = normalize(prediction).split(), normalize(truth).split()
    shared = sum((Counter(pred) & Counter(true)).values())
    if shared == 0:
        return 0.0
    precision, recall = shared / len(pred), shared / len(true)
    return 2 * precision * recall / (precision + recall)


def score(example, prediction):
    """Exact match and F1 for one prediction. Unanswerable questions: 1 only for a refusal."""
    if example["answer"] is None:
        right = float(is_refusal(prediction))
        return {"exact": right, "f1": right}
    if is_refusal(prediction):
        return {"exact": 0.0, "f1": 0.0}
    return {
        "exact": max(float(normalize(prediction) == normalize(a)) for a in example["all_answers"]),
        "f1": max(f1(prediction, a) for a in example["all_answers"]),
    }


def summary(examples, predictions):
    """The headline numbers for a list of predictions."""
    rows = [score(e, p) | {"answerable": e["answer"] is not None, "refused": is_refusal(p), "words": len(p.split())}
            for e, p in zip(examples, predictions, strict=True)]  # fmt: skip
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    mean = lambda values: round(100 * sum(values) / max(1, len(values)), 1)
    return {
        "exact_match": mean([r["exact"] for r in rows]),
        "f1": mean([r["f1"] for r in rows]),
        "f1_answerable": mean([r["f1"] for r in answerable]),
        "refused_when_no_answer": mean([r["refused"] for r in unanswerable]),
        "refused_when_answerable": mean([r["refused"] for r in answerable]),
        "average_words": round(sum(r["words"] for r in rows) / len(rows), 1),
    }
