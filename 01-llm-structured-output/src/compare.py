"""Compare two models and three prompt styles on the 50 labelled reviews.

    uv run python src/compare.py                       # both models
    uv run python src/compare.py --model qwen3:4b-instruct   # one model; the summary uses all saved results

For each model (local Qwen3 4B, Gemini 3.1 Flash-Lite) and each style (zero-shot, few-shot, few-shot with
the JSON schema enforced by the API), every review is extracted with up to 2 retries. Saves, per model:
    outputs/results/requests_<model>.jsonl    one line per model call: tokens, cost, seconds, valid or not
    outputs/results/extractions_<model>.csv   one line per review and style: the answer and if it was right
and for all models together:
    outputs/results/extractions.csv, outputs/results/comparison.csv (the summary table)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.extract import as_prompt, extract
from src.llm import API, LOCAL

RESULTS = LAB / "outputs" / "results"
STYLES = ["zero-shot", "few-shot", "schema"]


def slug(model):
    """A file-name-safe version of the model name: qwen3:4b-instruct -> qwen3-4b-instruct."""
    return model.replace(":", "-")


def run(reviews, model):
    """All styles for one model. Returns one row per review and style."""
    rows = []
    RESULTS.mkdir(parents=True, exist_ok=True)
    # line-buffered (buffering=1): every line is on disk at once, so progress can be watched
    with open(RESULTS / f"requests_{slug(model)}.jsonl", "w", buffering=1) as log:
        for style in STYLES:
            for review in reviews.itertuples():
                result = extract(model, as_prompt(review.title, review.content), style)
                for attempt, reply in enumerate(result.replies, 1):
                    line = {"model": model, "style": style, "review": review.id, "attempt": attempt}
                    line |= {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
                    line |= {"seconds": round(reply.seconds, 3), "cost_usd": reply.cost}
                    line["network_retries"] = reply.network_retries
                    line["valid"] = result.info is not None and attempt == result.attempts
                    log.write(json.dumps(line) + "\n")
                info = result.info
                rows.append(
                    {
                        "model": model,
                        "style": style,
                        "review": review.id,
                        "label": review.label,
                        "valid": info is not None,
                        "attempts": result.attempts,
                        "sentiment": info.sentiment if info else None,
                        "product": info.product if info else None,
                        "complaint": info.complaint if info else None,
                        "correct": info is not None and info.sentiment == review.label,
                        "input_tokens": sum(r.input_tokens for r in result.replies),
                        "output_tokens": sum(r.output_tokens for r in result.replies),
                        "seconds": sum(r.seconds for r in result.replies),
                        "cost_usd": sum(r.cost for r in result.replies),
                        "network_retries": sum(r.network_retries for r in result.replies),
                        "errors": " | ".join(result.errors),
                    }
                )
            done = pd.DataFrame(rows).query("model == @model and style == @style")
            print(f"{model:22s} {style:10s} valid {done.valid.mean():.0%}  correct {done.correct.mean():.0%}")
    return pd.DataFrame(rows)


def summary(table):
    """One row per model and style."""
    grouped = table.groupby(["model", "style"], sort=False)
    return pd.DataFrame(
        {
            "valid first try %": grouped["attempts"].apply(lambda a: 100 * (a == 1).mean()),
            "valid after retries %": 100 * grouped["valid"].mean(),
            "sentiment accuracy %": 100 * grouped["correct"].mean(),
            "input tokens per review": grouped["input_tokens"].mean(),
            "output tokens per review": grouped["output_tokens"].mean(),
            "median seconds per review": grouped["seconds"].median(),
            "p95 seconds per review": grouped["seconds"].quantile(0.95),
            "USD per 1,000 reviews": 1000 * grouped["cost_usd"].mean(),
            "network retries": grouped["network_retries"].sum(),
        }
    ).round(3)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=[LOCAL, API], help="run only this model (default: both)")
    args = parser.parse_args()
    reviews = pd.read_csv(LAB / "data" / "reviews.csv")
    for model in [args.model] if args.model else [LOCAL, API]:
        # saved as soon as a model is done, so a later crash doesn't lose it
        run(reviews, model).to_csv(RESULTS / f"extractions_{slug(model)}.csv", index=False)
    saved = [RESULTS / f"extractions_{slug(m)}.csv" for m in [LOCAL, API]]
    table = pd.concat([pd.read_csv(path) for path in saved if path.exists()])
    table.to_csv(RESULTS / "extractions.csv", index=False)
    result = summary(table)
    result.to_csv(RESULTS / "comparison.csv")
    print(result.to_string())


if __name__ == "__main__":
    main()
