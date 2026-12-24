"""The RAG app from the previous lab, with every request traced in MLflow.

A trace is a tree of spans, one per step: search, rerank, generate. Each span records its inputs,
outputs and time, so a bad answer can be followed back to the step that caused it.
"""

import time

import mlflow
import ollama
from mlflow.entities import Document, SpanType

from src import rag

# the one change this lab measures: version 1 is the RAG app's prompt; version 2 is stricter
PROMPTS = {
    "v1": rag.SYSTEM,
    "v2": f"""You answer questions using only the numbered sources below the question.
Rules:
- Answer only what the question asks. Do not explain why, add background, or describe related ideas.
- Every sentence must state something that is written in a source, and end with its citation, like [1] or [2][4].
- If a fact is not in the sources, leave it out, even if you know it is true.
- Keep the answer short: one or two sentences.
- If the sources do not contain the answer, reply with exactly: {rag.REFUSAL}""",
}


class TracedRAG:
    """Answers questions like the RAG app, and records each step as a span in an MLflow trace."""

    def __init__(self, retriever, prompt="v1"):
        self.retriever = retriever
        self.prompt = prompt

    @mlflow.trace(name="hybrid_search", span_type=SpanType.RETRIEVER)
    def search(self, question, n=20):
        """BM25 + embeddings, merged with reciprocal rank fusion: 20 candidates."""
        ids = self.retriever.hybrid(question, n)
        # returning Documents lets the MLflow page show the retrieved text
        return [Document(page_content=self.retriever.chunks[i].text, id=str(i)) for i in ids]

    @mlflow.trace(name="rerank", span_type=SpanType.RERANKER)
    def rerank(self, question, candidates, k=5):
        """The bge cross-encoder reorders the candidates; the best k are kept."""
        ranked = self.retriever.rerank(question, [int(d.id) for d in candidates])[:k]
        return [
            Document(
                page_content=self.retriever.chunks[i].text,
                id=str(i),
                metadata={"article": self.retriever.chunks[i].article, "score": round(score, 4)},
            )
            for i, score in ranked
        ]

    def generate(self, question, sources):
        """Ask the local model, with the sources in the prompt. Recorded as a chat-model span."""
        pairs = [(self.retriever.chunks[int(d.id)], d.metadata["score"]) for d in sources]
        messages = rag.build_messages(question, pairs)
        messages[0]["content"] = PROMPTS[self.prompt]  # the system prompt of the chosen version
        with mlflow.start_span(name="generate", span_type=SpanType.CHAT_MODEL) as span:
            span.set_inputs({"messages": messages})
            span.set_attributes({"model": rag.LLM, "prompt_version": self.prompt, "temperature": 0})
            reply = ollama.chat(
                model=rag.LLM,
                messages=messages,
                options={"temperature": 0, "num_ctx": 6144},
                keep_alive="10m",
            )
            text = reply["message"]["content"].strip()
            span.set_outputs(text)
            span.set_attributes(
                {"input_tokens": reply["prompt_eval_count"], "output_tokens": reply["eval_count"]}
            )
        return text, reply["prompt_eval_count"], reply["eval_count"]

    @mlflow.trace(name="rag", span_type=SpanType.CHAIN)
    def __call__(self, question):
        """The whole request: search, rerank, gate, generate. Returns what the scorers need."""
        started = time.perf_counter()
        sources = self.rerank(question, self.search(question))
        if sources[0].metadata["score"] < rag.GATE:
            text, tokens_in, tokens_out = rag.REFUSAL, 0, 0  # nothing relevant: refuse without the model
        else:
            text, tokens_in, tokens_out = self.generate(question, sources)
        return {
            "answer": text,
            "refused": rag.is_refusal(text),
            "cited": rag.cited_numbers(text),
            "sources": [
                {"chunk": int(d.id), "article": d.metadata["article"], "score": d.metadata["score"]}
                for d in sources
            ],
            "seconds": round(time.perf_counter() - started, 2),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
        }
