"""Turn a free-text product review into checked, structured data.

    result = extract("qwen3:4b-instruct", review_text, style="few-shot")
    result.info.sentiment, result.info.product, result.info.complaint, result.attempts

Pydantic checks every answer. If it is not valid, the error is sent back to the model and it tries again.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.llm import chat


class ReviewInfo(BaseModel):
    """The structure we want for every review. Pydantic refuses anything else."""

    model_config = ConfigDict(extra="forbid")  # no extra fields allowed

    sentiment: Literal["positive", "negative"]
    product: str = Field(min_length=1, max_length=60, description="What is reviewed, in 1 to 6 words")
    complaint: str | None = Field(
        max_length=200, description="The main complaint in one short sentence, or null if there is none"
    )


SCHEMA = ReviewInfo.model_json_schema()  # the same rules as a JSON schema, for constrained decoding

SYSTEM = (
    "You extract information from Amazon product reviews. "
    "Answer with one JSON object and nothing else, with exactly these keys:\n"
    '- "sentiment": "positive" or "negative" (the reviewer\'s overall opinion)\n'
    '- "product": what is reviewed, in 1 to 6 words (for example "wireless headphones")\n'
    '- "complaint": the main complaint in one short sentence, or null if there is none'
)

# two worked examples ("few-shot"): they show the format and how to handle a mixed review
EXAMPLES = [
    (
        (
            "Title: Works, but loud\nReview: The blender crushes ice well and was cheap, but it is so loud "
            "that I can't use it in the morning without waking everyone."
        ),
        '{"sentiment": "positive", "product": "blender", "complaint": "It is very loud."}',
    ),
    (
        (
            "Title: Do not buy\nReview: This phone case cracked after two weeks and the seller never answered "
            "my emails."
        ),
        '{"sentiment": "negative", "product": "phone case", "complaint": "It cracked after two weeks."}',
    ),
]


def as_prompt(title, content):
    return f"Title: {title}\nReview: {content}"


def messages_for(review, style):
    """zero-shot: only the review. few-shot: the two examples first, as earlier turns of the chat."""
    messages = []
    if style != "zero-shot":
        for example, answer in EXAMPLES:
            messages += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    return [*messages, {"role": "user", "content": review}]


def parse(text):
    """Model text -> ReviewInfo. Accepts the JSON inside ```json fences, a common habit of chat models.

    Raises json.JSONDecodeError or pydantic.ValidationError when the answer is not right.
    """
    found = re.search(r"\{.*\}", text, re.DOTALL)  # from the first { to the last }
    return ReviewInfo.model_validate(json.loads(found.group(0) if found else text))


@dataclass
class Result:
    info: ReviewInfo | None  # None if every attempt failed
    attempts: int  # 1 = right the first time
    replies: list = field(default_factory=list)  # every model call, for tokens, cost and time
    errors: list = field(default_factory=list)  # what was wrong with each failed attempt


def extract(model, review, style="few-shot", max_retries=2, temperature=0.0):
    """Ask, check, and if the answer is wrong, show the model its error and ask again (up to max_retries).

    style: "zero-shot", "few-shot", or "schema" (few-shot + the API forces JSON matching SCHEMA).
    """
    messages = messages_for(review, style)
    result = Result(None, 0)
    for _ in range(1 + max_retries):
        result.attempts += 1
        reply = chat(
            model,
            messages,
            system=SYSTEM,
            temperature=temperature,
            json_schema=SCHEMA if style == "schema" else None,
        )
        result.replies.append(reply)
        try:
            result.info = parse(reply.text)
            return result
        except (json.JSONDecodeError, ValidationError) as error:
            short = str(error).split("\n    For further information")[0][:400]  # keep the useful part
            result.errors.append(short)
            # show the model its own answer and what was wrong with it
            messages = [
                *messages,
                {"role": "assistant", "content": reply.text},
                {
                    "role": "user",
                    "content": f"That answer is not valid: {short}\nReply again with only the JSON.",
                },
            ]
    return result
