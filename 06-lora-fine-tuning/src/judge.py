"""The LLM-judge method from the evaluation lab, used on base vs fine-tuned answers.

Gemini sees the passage, the question, the reference answer and one model answer, and grades it:
- correct: correct / partial / wrong compared with the reference ("I don't know" is correct when there is no answer)
- faithful: everything in the answer is stated in the passage
- concise: the answer is a short phrase, not a sentence or an explanation
Run it with:  uv run python -m src.judge   (after src.generate base and finetuned)
"""

import json
import os
import re
import time
from typing import Literal

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.generate import RESULTS
from src.task import REFUSAL, load

GEMINI = "gemini-3.1-flash-lite"
GAP_SECONDS = 4.2  # free tier: at most 15 calls a minute
N_QUESTIONS = 30


class Verdict(BaseModel):
    """What the judge must return. The reason comes first, so the model explains before it decides."""

    reasoning: str = Field(description="One sentence explaining the grades.")
    correct: Literal["correct", "partial", "wrong"] = Field(description="Compared with the reference answer.")
    faithful: bool = Field(description="True if everything in the answer is stated in the passage.")
    concise: bool = Field(description="True if the answer is a short phrase with nothing extra.")


SYSTEM = f"""You grade answers to reading-comprehension questions. The model had to answer using only the
passage, with the shortest answer copied from it, or reply exactly "{REFUSAL}" when the passage does not contain the answer.

- correct: "correct" if the answer means the same as the reference answer (other wording is fine);
  "partial" if it has the right fact plus wrong parts or misses part of it; "wrong" otherwise.
  When the reference is "{REFUSAL}", only a refusal is correct.
- faithful: true if everything in the answer is stated in the passage. A refusal is faithful.
- concise: true if the answer is a short phrase with no explanation or extra sentences.
Reply with JSON only."""


def judge(client, example, answer, tries=6):
    """One Gemini call with retries on rate limits and server errors."""
    reference = example["answer"] or REFUSAL
    prompt = f"PASSAGE:\n{example['context']}\n\nQUESTION:\n{example['question']}\n\n" \
             f"REFERENCE ANSWER:\n{reference}\n\nANSWER TO GRADE:\n{answer}"  # fmt: skip
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
        response_json_schema=Verdict.model_json_schema(),
    )
    for attempt in range(tries):
        time.sleep(GAP_SECONDS)
        try:
            reply = client.models.generate_content(model=GEMINI, contents=prompt, config=config)
            return Verdict.model_validate_json(reply.text)
        except Exception as error:  # the SDK raises several error types; temporary ones are retried
            temporary = (
                getattr(error, "code", None) in {429, 500, 503, 504} or "time" in type(error).__name__.lower()
            )
            if not temporary or attempt == tries - 1:
                raise
            hint = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
            time.sleep(float(hint.group(1)) + 1 if hint else 2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def main():
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 30_000}
    )  # key from the environment; timeout in ms
    # the same 30 questions for both models: every 10th test question, half of them unanswerable
    examples = load("test")[::10][:N_QUESTIONS]
    rows = []
    for name in ["base", "finetuned"]:
        answers = pd.read_csv(RESULTS / f"answers_{name}.csv", keep_default_na=False).set_index("id")[
            "prediction"
        ]
        for example in examples:
            verdict = judge(client, example, answers[example["id"]])
            print(f"{name} {len(rows) + 1:>2}: {verdict.correct}", flush=True)
            rows.append({"model": name, "id": example["id"], "question": example["question"],
                         "reference": example["answer"] or REFUSAL, "answer": answers[example["id"]],
                         "answerable": example["answer"] is not None} | verdict.model_dump())  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "judge.csv", index=False)
    table["correct_score"] = table.correct.map({"correct": 1.0, "partial": 0.5, "wrong": 0.0})
    summary = table.groupby("model")[["correct_score", "faithful", "concise"]].mean().mul(100).round(1)
    (RESULTS / "judge_summary.json").write_text(json.dumps(summary.to_dict(orient="index"), indent=1))
    print(summary)


if __name__ == "__main__":
    main()
