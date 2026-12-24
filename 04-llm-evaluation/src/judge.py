"""An LLM as a judge: grades one RAG answer for faithfulness, relevance and correctness.

Two judges use the same prompt and JSON schema:
- Gemini 3.1 Flash-Lite (API): a different, larger model than the one that wrote the answers.
- Qwen3 4B (local, Ollama): free, but it is the same model that wrote the answers, so it may go easy on them.
"""

import os
import re
import threading
import time
from typing import Literal

import ollama
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI = "gemini-3.1-flash-lite"
LOCAL = "qwen3:4b-instruct"
GAP_SECONDS = float(os.environ.get("GEMINI_MIN_GAP_SECONDS", "4.2"))  # free tier: at most 15 calls a minute
TIMEOUT_SECONDS = 30


class Verdict(BaseModel):
    """What the judge must return. The reasons come first, so the model thinks before it decides."""

    unsupported_claims: list[str] = Field(
        description="Every claim in the answer that the sources do not state. Empty if all are supported."
    )
    reasoning: str = Field(description="One or two sentences explaining the three grades.")
    faithful: bool = Field(description="True if every claim in the answer is supported by the sources.")
    relevant: bool = Field(description="True if the answer addresses the question that was asked.")
    correct: Literal["correct", "partial", "wrong"] = Field(
        description="Compared with the reference answer: all key facts, only some, or wrong/missing."
    )


SYSTEM = """You grade answers from a question-answering system that must answer ONLY from the numbered sources it was given.

Grade three things:
1. faithful: is EVERY claim in the answer stated in the sources? Background facts, explanations or
   details that are not in the sources are unsupported, even if they are true in the real world.
   List each unsupported claim. Citation numbers like [1] are not claims. An answer that only says
   "I don't know" is faithful.
2. relevant: does the answer address the question that was asked? "I don't know" is not relevant.
3. correct: compare with the reference answer. "correct" = it has the key facts of the reference;
   "partial" = some key facts, or a key fact is vague; "wrong" = key facts missing or contradicted,
   or the answer is "I don't know". Extra true details do not make an answer wrong.

Reply with JSON only."""


def judge_prompt(question, reference, sources, answer):
    """The user message: everything the judge needs to see."""
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(sources, 1))
    return (
        f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\n"
        f"SOURCES GIVEN TO THE SYSTEM:\n{numbered}\n\nANSWER TO GRADE:\n{answer}"
    )


def scores(verdict):
    """Turn a verdict into numbers: 1 = good, 0 = bad (correctness: partial = 0.5)."""
    return {
        "faithfulness": float(verdict.faithful),
        "relevance": float(verdict.relevant),
        "correctness": {"correct": 1.0, "partial": 0.5, "wrong": 0.0}[verdict.correct],
    }


# ---- Gemini judge ------------------------------------------------------------------------------

_client = None
_lock = threading.Lock()  # only one Gemini call at a time, even if MLflow uses several threads
_last_call = 0.0


def _gemini():
    """One client for the whole run. The key is read from the environment, never from a file."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": TIMEOUT_SECONDS * 1000}
        )
    return _client


def _retry_wait(error, attempt):
    """How long to wait after an error: the server's "retry in Xs" if it gave one, else 2, 4, 8... seconds."""
    hint = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
    return float(hint.group(1)) + 1 if hint else 2 ** (attempt + 1)


def _is_temporary(error):
    """Errors worth retrying: rate limit (429), server trouble (500, 503, 504) and timeouts."""
    return getattr(error, "code", None) in {429, 500, 503, 504} or "timeout" in type(error).__name__.lower()


def judge_gemini(question, reference, sources, answer, tries=6):
    """Grade with Gemini. Waits between calls to stay under the free-tier limit, and retries temporary errors."""
    global _last_call
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
        response_json_schema=Verdict.model_json_schema(),  # the server can only write JSON that fits
    )
    with _lock:
        for attempt in range(tries):
            time.sleep(max(0.0, _last_call + GAP_SECONDS - time.monotonic()))
            _last_call = time.monotonic()
            try:
                reply = _gemini().models.generate_content(
                    model=GEMINI, contents=judge_prompt(question, reference, sources, answer), config=config
                )
                return Verdict.model_validate_json(reply.text)
            except Exception as error:  # the SDK raises several error types; only temporary ones are retried
                if not _is_temporary(error) or attempt == tries - 1:
                    raise
                time.sleep(_retry_wait(error, attempt))
    raise RuntimeError("unreachable")


# ---- local judge -------------------------------------------------------------------------------


class ShortVerdict(Verdict):
    """The same fields with length limits. Without them the 4B model wrote 2,000-character reasons,
    ran out of tokens in the middle of a string and returned broken JSON on most questions."""

    unsupported_claims: list[str] = Field(
        max_length=5, description=Verdict.model_fields["unsupported_claims"].description
    )
    reasoning: str = Field(max_length=300, description=Verdict.model_fields["reasoning"].description)


def judge_local(question, reference, sources, answer):
    """Grade with the local Qwen3 4B model through Ollama, with the same prompt and a length-limited schema."""
    reply = ollama.chat(
        model=LOCAL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": judge_prompt(question, reference, sources, answer)},
        ],
        format=ShortVerdict.model_json_schema(),  # Ollama limits the output to this schema, lengths included
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 600},  # a safety stop
        keep_alive="10m",
    )
    return ShortVerdict.model_validate_json(reply["message"]["content"])
