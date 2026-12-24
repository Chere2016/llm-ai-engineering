"""Retrieval-augmented generation: find sources, put them in the prompt, answer with citations.

The language model only sees the 5 retrieved chunks, numbered [1] to [5]. It must answer from them,
cite them by number, and say it doesn't know when they don't hold the answer.
"""

import re
import time
from dataclasses import dataclass, field

import ollama

LLM = "qwen3:4b-instruct"  # the local model from the structured output lab, run by Ollama
REFUSAL = "I don't know based on these articles."
# below this reranker score, no source is relevant enough: we refuse without asking the model
# (chosen on the evaluation questions, see the notebook; scores go from 0 to 1)
GATE = 0.05

SYSTEM = f"""You answer questions using only the numbered sources below the question.
Rules:
- Use only facts that are written in the sources. Do not add facts from your own memory.
- After every sentence, cite the sources it comes from, like [1] or [2][4].
- Keep the answer short: one to three sentences.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}"""


@dataclass
class Answer:
    """One answer with everything needed to show it and to check it."""

    question: str
    text: str
    sources: list = field(default_factory=list)  # (Chunk, reranker score) pairs, numbered from 1
    refused: bool = False
    gated: bool = False  # True if we refused before calling the model
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cited(self):
        """Source numbers the answer cites, in order, without repeats, e.g. [2, 1]."""
        return cited_numbers(self.text)


def format_sources(sources):
    """The sources as numbered blocks: [1] (article title) chunk text."""
    return "\n\n".join(f"[{i}] ({chunk.article})\n{chunk.text}" for i, (chunk, _) in enumerate(sources, 1))


def build_messages(question, sources):
    """The chat messages sent to the model: the rules, then the question and its sources."""
    user = f"Question: {question}\n\nSources:\n\n{format_sources(sources)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def cited_numbers(text):
    """Find citations such as [1], [2][4] or [1, 3] in an answer."""
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in re.split(r"\s*,\s*", group):
            if int(number) not in numbers:
                numbers.append(int(number))
    return numbers


def is_refusal(text):
    """True if the answer says it doesn't know (the model sometimes adds a few words around it)."""
    return "don't know" in text.lower() or "do not know" in text.lower()


def ask(question, retriever, mode="hybrid+rerank", gate=GATE, stream=False):
    """Answer a question. With stream=True, yields pieces of text and then the finished Answer."""
    started = time.perf_counter()
    sources = retriever.search(question, mode=mode, k=5)
    best = sources[0][1] if sources and sources[0][1] is not None else 1.0
    if gate is not None and best < gate:
        # nothing relevant was found: refuse at once, the model is never called
        answer = Answer(question, REFUSAL, sources, refused=True, gated=True)
        answer.seconds = time.perf_counter() - started
        yield from ([REFUSAL, answer] if stream else [answer])
        return

    reply = ollama.chat(
        model=LLM,
        messages=build_messages(question, sources),
        options={"temperature": 0, "num_ctx": 6144},  # temperature 0: the same answer every time
        keep_alive="10m",
        stream=True,
    )
    text, last = "", None
    for piece in reply:
        text += piece["message"]["content"]
        last = piece
        if stream:
            yield piece["message"]["content"]
    answer = Answer(question, text.strip(), sources, refused=is_refusal(text))
    answer.seconds = time.perf_counter() - started
    answer.input_tokens, answer.output_tokens = last["prompt_eval_count"], last["eval_count"]
    yield answer


def answer(question, retriever, **options):
    """The finished Answer, without streaming."""
    return list(ask(question, retriever, **options))[-1]
