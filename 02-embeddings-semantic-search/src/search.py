"""Embedding models and the Qdrant vector database: build an index of chunks and search it."""

import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.chunking import Chunk

# the two embedding models we compare
MODELS = {
    # small and fast: 22 million parameters, 384 numbers per text, reads at most 256 of its tokens
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    # larger and newer: 0.6 billion parameters, 1024 numbers per text, reads up to 32,000 tokens
    "Qwen3-Embedding": "Qwen/Qwen3-Embedding-0.6B",
}
# chunks are always counted with this tokenizer, so both models get exactly the same chunks
CHUNK_TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"


def load_model(name):
    """Load an embedding model onto the GPU (or the CPU if there is none)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "Qwen3-Embedding":
        # half precision (float16) halves the memory; the model card asks for left padding
        model = SentenceTransformer(
            MODELS[name],
            device=device,
            model_kwargs={"torch_dtype": torch.float16 if device == "cuda" else torch.float32},
            processor_kwargs={"padding_side": "left"},
        )
        model.max_seq_length = 1200  # enough for our longest chunks, and limits memory
        return model
    return SentenceTransformer(MODELS[name], device=device)


def embed_chunks(model, chunks, batch_size=16):
    """One vector per chunk. normalize_embeddings makes every vector length 1, so dot product = cosine."""
    return model.encode_document(
        [chunk.text for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def embed_questions(model, questions):
    """One vector per question. encode_query adds the model's search instruction if it has one (Qwen3 does)."""
    return model.encode_query(questions, normalize_embeddings=True, convert_to_numpy=True)


def build_index(client: QdrantClient, name, chunks, vectors):
    """Create a Qdrant collection and store every chunk with its vector."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
    )
    # the payload is the extra information we get back with each search result
    points = [
        models.PointStruct(
            id=i,
            vector=vector.tolist(),
            payload={"article": c.article, "start": c.start, "end": c.end, "text": c.text},
        )
        for i, (c, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    client.upload_points(name, points, batch_size=256)


def search(client: QdrantClient, name, question_vector, k=5):
    """The k chunks closest to the question, best first, with their cosine scores."""
    hits = client.query_points(name, query=question_vector.tolist(), limit=k, with_payload=True).points
    return [
        (Chunk(h.payload["article"], h.payload["start"], h.payload["end"], h.payload["text"]), h.score)
        for h in hits
    ]
