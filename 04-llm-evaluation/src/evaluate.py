"""Evaluate the RAG app on the 50 test questions with MLflow GenAI evaluation.

  uv run python -m src.evaluate v1     the original prompt
  uv run python -m src.evaluate v2     the stricter prompt (the one change)

For every question MLflow runs the traced app (predict_fn), then the scorers:
- retrieval_recall (code): is the answer sentence in one of the 5 sources?
- gemini_* (LLM judge): faithfulness, relevance, correctness
- local_* (LLM judge): the same three, from the local model
Results: an MLflow run in data/mlflow.db, plus outputs/results/per_question_<version>.csv and summary_<version>.json.
"""

import json
import os
import sys

# one question at a time: the GPU runs one model call at once, and Gemini's free tier allows 15 calls a minute
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")

import mlflow
import pandas as pd
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from src.chunking import LAB, answer_span, is_hit, load_articles
from src.judge import GEMINI, LOCAL, judge_gemini, judge_local, scores
from src.pipeline import PROMPTS, TracedRAG
from src.retrieval import Retriever

RESULTS = LAB / "outputs" / "results"
TRACKING = f"sqlite:///{LAB / 'data' / 'mlflow.db'}"  # a local database file, not in git


def setup_mlflow():
    """Store runs and traces in a local database, in one experiment."""
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment("rag-evaluation")


def load_dataset():
    """The 50 questions in MLflow's format: inputs for the app, expectations for the scorers."""
    articles = load_articles()
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    return [
        {
            "inputs": {"question": q["question"]},
            "expectations": {
                "reference": q["reference"],
                "article": q["article"],
                "span": list(answer_span(articles, q)),  # where the answer sentence is in its article
                "type": q["type"],
            },
        }
        for q in questions
    ]


def make_scorers(retriever, rows):
    """The scorers. Each also writes its results into `rows`, one dict per question, for our own tables."""

    @scorer
    def retrieval_recall(inputs, outputs, expectations):
        """1 if a source holds the answer sentence (checked in code, no LLM)."""
        found = any(
            is_hit(retriever.chunks[s["chunk"]], expectations["article"], tuple(expectations["span"]))
            for s in outputs["sources"]
        )
        rows.setdefault(inputs["question"], {}).update(
            question=inputs["question"],
            type=expectations["type"],
            answer=outputs["answer"],
            refused=outputs["refused"],
            retrieval_recall=float(found),
            seconds=outputs["seconds"],
            input_tokens=outputs["input_tokens"],
            output_tokens=outputs["output_tokens"],
        )
        return Feedback(value=float(found))

    def judge_scorer(prefix, judge):
        """A scorer that makes one judge call and returns three grades."""

        @scorer(name=f"{prefix}_judge")
        def grade(inputs, outputs, expectations):
            sources = [retriever.chunks[s["chunk"]].text for s in outputs["sources"]]
            verdict = judge(inputs["question"], expectations["reference"], sources, outputs["answer"])
            numbers = scores(verdict)
            rows.setdefault(inputs["question"], {}).update(
                {f"{prefix}_{name}": value for name, value in numbers.items()}
                | {
                    f"{prefix}_unsupported": " | ".join(verdict.unsupported_claims),
                    f"{prefix}_reasoning": verdict.reasoning,
                }
            )
            return [
                Feedback(name=f"{prefix}_{name}", value=value, rationale=verdict.reasoning)
                for name, value in numbers.items()
            ]

        return grade

    return [retrieval_recall, judge_scorer("gemini", judge_gemini), judge_scorer("local", judge_local)]


def main(version):
    setup_mlflow()
    retriever = Retriever(reranker="bge")
    app = TracedRAG(retriever, prompt=version)

    def predict_fn(question):
        """MLflow calls this with each row's inputs."""
        return app(question)

    rows = {}
    with mlflow.start_run(run_name=f"prompt-{version}"):
        # parameters make runs comparable in the MLflow page
        mlflow.log_params({
            "prompt_version": version, "generator": "qwen3:4b-instruct", "search": "hybrid+rerank (bge)",
            "chunk_tokens": 500, "top_k": 5, "judge": GEMINI, "second_judge": LOCAL,
        })  # fmt: skip
        mlflow.log_text(PROMPTS[version], "system_prompt.txt")
        result = mlflow.genai.evaluate(
            data=load_dataset(), predict_fn=predict_fn, scorers=make_scorers(retriever, rows)
        )

    table = pd.DataFrame(rows.values())
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"per_question_{version}.csv", index=False)
    numeric = ["retrieval_recall", "gemini_faithfulness", "gemini_relevance", "gemini_correctness",
               "local_faithfulness", "local_relevance", "local_correctness", "seconds", "output_tokens"]  # fmt: skip
    summary = {"version": version, "mlflow_run": result.run_id} | table[numeric].mean().round(3).to_dict()
    summary["explain_gemini_faithfulness"] = round(
        table[table.type == "explain"].gemini_faithfulness.mean(), 3
    )
    (RESULTS / f"summary_{version}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
