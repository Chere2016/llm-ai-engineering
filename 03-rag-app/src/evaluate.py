"""Measure the RAG app: first the retrieval, then the full answers.

  uv run python -m src.evaluate retrieval   6 search modes on the 40 questions -> outputs/results/retrieval*.csv
  uv run python -m src.evaluate answers     40 questions + 10 out-of-scope ones -> outputs/results/answers.csv

Retrieval: does a chunk with the answer sentence come back in the top 5 (hit rate at 5)?
Answers: is the key fact in the answer, are the citations real, does it refuse the 10 questions
the articles can't answer?
"""

import json
import sys

import pandas as pd
import torch

from src.chunking import LAB, answer_span, is_hit, load_articles
from src.rag import GATE, answer
from src.retrieval import Retriever

RESULTS = LAB / "outputs" / "results"
MODES = ["dense", "keyword", "hybrid", "dense+rerank", "hybrid+rerank"]


def load_questions():
    """The 40 test questions, each with the position of its answer sentence."""
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    articles = load_articles()
    for q in questions:
        q["span"] = answer_span(articles, q)
    return questions


def first_hit(results, q):
    """Rank (1-5) of the first result that holds the answer sentence, or None."""
    return next((i for i, (c, _) in enumerate(results, 1) if is_hit(c, q["article"], q["span"])), None)


def scores(ranks):
    """Hit rate at 5, hit rate at 1 and MRR for a list of ranks (None = missed)."""
    n = len(ranks)
    return {
        "hit_rate_at_5": sum(r is not None for r in ranks) / n,
        "hit_rate_at_1": sum(r == 1 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def evaluate_retrieval():
    questions = load_questions()
    rows = []
    for reranker in ["bge", "minilm"]:
        retriever = Retriever(reranker=reranker)
        # without a reranker the modes are the same for both runs, so only measure them once
        modes = MODES if reranker == "bge" else ["hybrid+rerank"]
        for mode in modes:
            name = mode.replace("+rerank", f"+rerank ({reranker})") if "rerank" in mode else mode
            for q in questions:
                rank = first_hit(retriever.search(q["question"], mode=mode, k=5), q)
                rows.append({"mode": name, "set": q["set"], "question": q["question"], "rank": rank})
            print(name, scores([r["rank"] for r in rows if r["mode"] == name]))
        retriever.client.close()
        del retriever
        torch.cuda.empty_cache()

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "retrieval_per_question.csv", index=False)
    summarise_retrieval()


def summarise_retrieval():
    """One row per search mode, from the saved per-question ranks."""
    details = pd.read_csv(RESULTS / "retrieval_per_question.csv")
    summary = []
    for mode, group in details.groupby("mode", sort=False):
        ranks = [None if pd.isna(r) else int(r) for r in group["rank"]]  # an empty cell = missed
        summary.append(
            {
                "mode": mode,
                **scores(ranks),
                "hit_rate_at_5_first_20": group[group.set == "AI2"]["rank"].notna().mean(),
            }
        )
    pd.DataFrame(summary).to_csv(RESULTS / "retrieval.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


def evaluate_answers():
    """Full RAG (hybrid + bge reranker, top 5) with the gate switched off, so we see what the model does alone.

    The gate is then judged from the saved top reranker score of every question.
    """
    questions = load_questions()
    outside = json.loads((LAB / "out_of_scope.json").read_text(encoding="utf-8"))
    retriever = Retriever(reranker="bge")
    rows = []
    for q in questions + [{"question": o["question"], "near_topic": o["near_topic"]} for o in outside]:
        a = answer(q["question"], retriever, gate=None)
        in_scope = "article" in q
        holds_answer = [is_hit(c, q["article"], q["span"]) for c, _ in a.sources] if in_scope else []
        rows.append({
            "question": q["question"],
            "in_scope": in_scope,
            "near_topic": q.get("near_topic", False),
            "answer": a.text,
            "refused": a.refused,
            # correct = not refused and the key fact (e.g. "Minitab") appears in the answer
            "correct": in_scope and not a.refused and any(k.lower() in a.text.lower() for k in q["key"]),
            "answer_retrieved": any(holds_answer),
            "cites_something": bool(a.cited),
            # every cited number must be one of the 5 sources
            "citations_valid": all(1 <= n <= len(a.sources) for n in a.cited),
            # at least one cited source really contains the answer sentence
            "cites_answer_source": any(holds_answer[n - 1] for n in a.cited if 1 <= n <= len(holds_answer)),
            "top_score": round(a.sources[0][1], 4),
            "seconds": round(a.seconds, 2),
            "input_tokens": a.input_tokens,
            "output_tokens": a.output_tokens,
        })  # fmt: skip
        print(f"{'IN ' if in_scope else 'OUT'} {rows[-1]['correct']!s:5} {a.text[:110]!r}")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "answers.csv", index=False)

    inside, out = table[table.in_scope], table[~table.in_scope]
    answered = inside[~inside.refused]
    print(f"\nin scope: {inside.correct.mean():.0%} correct, {inside.refused.mean():.0%} refused")
    print(f"answered: {answered.cites_something.mean():.0%} cite a source, "
          f"{answered.citations_valid.mean():.0%} valid, {answered.cites_answer_source.mean():.0%} cite the right one")  # fmt: skip
    print(f"out of scope: {out.refused.mean():.0%} refused by the model")
    gated_in, gated_out = (inside.top_score < GATE).mean(), (out.top_score < GATE).mean()
    print(f"gate {GATE}: blocks {gated_out:.0%} of out-of-scope and {gated_in:.0%} of in-scope questions")


if __name__ == "__main__":
    {"retrieval": evaluate_retrieval, "summary": summarise_retrieval, "answers": evaluate_answers}[
        sys.argv[1]
    ]()
