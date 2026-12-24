"""Measure hit rate at 5 for every chunk size and embedding model, and save the tables.

For each chunk size: cut all 50 articles into chunks, embed them with each model, store them in Qdrant,
ask the 20 test questions, and check whether a chunk that holds the answer comes back in the top 5.

Run it with:  uv run python -m src.evaluate
Results:      outputs/results/hit_rate.csv (summary) and outputs/results/per_question.csv
"""

import json
import time

import pandas as pd
import torch
from qdrant_client import QdrantClient
from transformers import AutoTokenizer

from src.chunking import LAB, answer_span, chunk_all, is_hit, load_articles
from src.search import CHUNK_TOKENIZER, MODELS, build_index, embed_chunks, embed_questions, load_model, search

SIZES = [200, 500, 1000]  # chunk length in tokens
OVERLAP_SHARE = 0.2  # each chunk repeats the last 20% of the one before
K = 5  # how many results we look at


def truncated_share(model, chunks):
    """Share of chunks that are longer than the model can read (the rest is cut off and ignored)."""
    lengths = [len(ids) for ids in model.tokenizer([c.text for c in chunks])["input_ids"]]
    return sum(n > model.max_seq_length for n in lengths) / len(lengths)


def main():
    articles = load_articles()
    questions = json.loads((LAB / "questions.json").read_text(encoding="utf-8"))
    spans = [answer_span(articles, q) for q in questions]  # also checks every answer is really there
    tokenizer = AutoTokenizer.from_pretrained(CHUNK_TOKENIZER)
    client = QdrantClient(path=str(LAB / "data" / "qdrant"))  # local mode: a folder, no server
    summary, details = [], []

    chunks_by_size = {}
    for size in SIZES:
        overlap = int(size * OVERLAP_SHARE)
        chunks_by_size[size] = (overlap, chunk_all(articles, tokenizer, size, overlap))

    for model_name in MODELS:
        model = load_model(model_name)
        question_vectors = embed_questions(model, [q["question"] for q in questions])
        for size, (overlap, chunks) in chunks_by_size.items():
            started = time.perf_counter()
            vectors = embed_chunks(model, chunks)
            embed_seconds = time.perf_counter() - started
            collection = f"{model_name}-{size}".lower()
            build_index(client, collection, chunks, vectors)

            ranks = []
            for q, span, vector in zip(questions, spans, question_vectors, strict=True):
                results = search(client, collection, vector, k=K)
                # rank of the first chunk that holds the answer (1 = top result), None if not in the top 5
                rank = next(
                    (i + 1 for i, (c, _) in enumerate(results) if is_hit(c, q["article"], span)), None
                )
                ranks.append(rank)
                details.append({
                    "model": model_name, "chunk_tokens": size, "question": q["question"],
                    "article": q["article"], "rank": rank,
                    "top_article": results[0][0].article, "top_score": round(results[0][1], 3),
                })  # fmt: skip

            found = [r for r in ranks if r is not None]
            summary.append({
                "model": model_name,
                "chunk_tokens": size,
                "overlap_tokens": overlap,
                "chunks": len(chunks),
                "hit_rate_at_5": len(found) / len(ranks),
                "hit_rate_at_1": sum(r == 1 for r in found) / len(ranks),
                # mean reciprocal rank: 1 for rank 1, 0.5 for rank 2, ... 0 if missing; higher is better
                "mrr": sum(1 / r for r in found) / len(ranks),
                "chunks_cut_off": truncated_share(model, chunks),
                "embed_seconds": round(embed_seconds, 1),
            })  # fmt: skip
            print(summary[-1])
        del model
        torch.cuda.empty_cache()  # free the GPU before loading the next model

    out = LAB / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(out / "hit_rate.csv", index=False)
    pd.DataFrame(details).to_csv(out / "per_question.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
