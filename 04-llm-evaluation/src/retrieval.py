"""Find the chunks that answer a question: dense search, BM25 keyword search, hybrid, and a reranker.

The index is built once with `uv run python -m src.retrieval` (chunks + vectors into data/),
and then loaded by the notebook, the evaluation and the chat app.
"""

import json
import re
from dataclasses import asdict

import numpy as np
import torch
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoTokenizer

from src.chunking import LAB, Chunk, chunk_all, load_articles

EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"  # the best model from the semantic search lab
RERANKERS = {
    # strong reranker: 568 million parameters, reads up to 8,192 tokens
    "bge": "BAAI/bge-reranker-v2-m3",
    # small and fast: 22 million parameters, trained on web search queries, reads 512 tokens
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",
}
CHUNK_TOKENS, OVERLAP = 500, 100  # the setting chosen in the semantic search lab
COLLECTION = "wikipedia"
CHUNKS_FILE = LAB / "data" / "chunks.jsonl"
QDRANT_PATH = LAB / "data" / "qdrant"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# very common words that say nothing about the topic; BM25 ignores them
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with",
    "would", "you", "your",
}  # fmt: skip


def words(text):
    """Split text into lowercase words for BM25, without stopwords. "Who wrote BERT?" -> ["wrote", "bert"]."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def reciprocal_rank_fusion(rankings, k=60):
    """Merge several ranked lists of chunk ids into one.

    Each list gives a chunk 1 / (k + rank) points; points from all lists are added.
    A chunk near the top of both lists beats one at the top of only one. k = 60 is the usual value:
    it stops the very first places from counting too much. Only ranks are used, never raw scores,
    so it doesn't matter that BM25 scores and cosine scores are on different scales.
    """
    points = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] = points.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(points, key=points.get, reverse=True)


def load_embedder():
    """The Qwen3 embedding model in half precision on the GPU."""
    model = SentenceTransformer(
        EMBEDDER,
        device=DEVICE,
        model_kwargs={"torch_dtype": torch.float16 if DEVICE == "cuda" else torch.float32},
        processor_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 700
    return model


def build_index():
    """Cut the articles into chunks, embed them and save chunks + vectors in data/. Takes about 40 s on a GPU."""
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER)
    chunks = chunk_all(load_articles(), tokenizer, CHUNK_TOKENS, OVERLAP)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as out:
        out.writelines(json.dumps(asdict(chunk)) + "\n" for chunk in chunks)
    vectors = load_embedder().encode_document(
        [c.text for c in chunks], batch_size=16, normalize_embeddings=True, convert_to_numpy=True
    )
    client = QdrantClient(path=str(QDRANT_PATH))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
    )
    # the point id is the chunk's line number in chunks.jsonl, so both searches use the same ids
    client.upload_points(
        COLLECTION, [models.PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(vectors)]
    )
    client.close()
    print(f"{len(chunks)} chunks indexed")


class Retriever:
    """Loads the index once and answers search requests in several ways."""

    def __init__(self, reranker="bge"):
        lines = CHUNKS_FILE.read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk(**json.loads(line)) for line in lines]
        # BM25 is quick to build, so it lives in memory; it needs every chunk as a list of words
        self.bm25 = BM25Okapi([words(f"{c.article} {c.text}") for c in self.chunks])
        self.client = QdrantClient(path=str(QDRANT_PATH))  # only one process may open this folder at a time
        self.embedder = load_embedder()
        self.reranker = None
        if reranker:
            self.reranker = CrossEncoder(
                RERANKERS[reranker], device=DEVICE, max_length=1024 if reranker == "bge" else 512
            )
            if DEVICE == "cuda" and reranker == "bge":
                self.reranker.model.half()  # half precision: half the memory, same ranking

    def dense(self, question, n=20):
        """Chunk ids ranked by embedding similarity (meaning)."""
        vector = self.embedder.encode_query([question], normalize_embeddings=True)[0]
        hits = self.client.query_points(COLLECTION, query=vector.tolist(), limit=n).points
        return [h.id for h in hits]

    def keyword(self, question, n=20):
        """Chunk ids ranked by BM25 (shared words, rare words count more)."""
        scores = self.bm25.get_scores(words(question))
        return [int(i) for i in np.argsort(scores)[::-1][:n]]

    def hybrid(self, question, n=20):
        """Both rankings merged with reciprocal rank fusion."""
        return reciprocal_rank_fusion([self.dense(question, n), self.keyword(question, n)])[:n]

    def rerank(self, question, chunk_ids):
        """Reorder candidates with the cross-encoder. Returns (chunk id, score) pairs, best first.

        Unlike the embedding model, a cross-encoder reads the question and the chunk *together*,
        so it can check whether the chunk really answers the question. It is too slow for all
        741 chunks, so it only reorders the 20 candidates found by the faster search.
        """
        pairs = [(question, self.chunks[i].text) for i in chunk_ids]
        scores = self.reranker.predict(pairs, batch_size=10)
        return sorted(zip(chunk_ids, scores.tolist(), strict=True), key=lambda pair: pair[1], reverse=True)

    def search(self, question, mode="hybrid+rerank", k=5, candidates=20):
        """The k best chunks as (Chunk, score) pairs. mode: dense, keyword, hybrid, or one of those + "+rerank"."""
        first_stage = mode.removesuffix("+rerank")
        ids = getattr(self, first_stage)(question, candidates)
        if mode.endswith("+rerank"):
            return [(self.chunks[i], s) for i, s in self.rerank(question, ids)[:k]]
        return [(self.chunks[i], None) for i in ids[:k]]


if __name__ == "__main__":
    build_index()
