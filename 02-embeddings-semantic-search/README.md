# Semantic search: embeddings, chunk sizes and a vector database

Searching 50 Wikipedia articles about machine learning by **meaning**, not keywords. Each article is cut into chunks, each chunk is turned into a vector by an embedding model, and the vectors go into a **Qdrant** vector database. Then 20 test questions, worded differently from the articles, measure how often the passage with the answer comes back in the top 5. I compared 3 chunk sizes and 2 embedding models.

**Result:** **Qwen3-Embedding 0.6B found the answer in the top 5 for 85–90% of the questions** at every chunk size. Small **MiniLM reached only 45–60%**, and it got *worse* with longer chunks: it reads at most 256 tokens, so **97–99% of the 500- and 1,000-token chunks were cut off** before being embedded, without any warning.

![Hit rate at 5 for each chunk size and model](outputs/hit_rate.png)

## The basics

| Word | Meaning |
|---|---|
| **embedding** | a list of numbers (a vector) that stands for the meaning of a text. Similar meanings get vectors that point in similar directions |
| **cosine similarity** | how close two vectors point: 1 = same direction, 0 = unrelated. cos(a, b) = a·b / (\|a\| \|b\|) |
| **token** | a piece of a word, the unit models read; one token is about 3/4 of an English word |
| **chunk** | a piece of a document, short enough to embed and to show as a search result |
| **overlap** | neighbouring chunks share some text (20% here), so a sentence cut at a border is still whole in one chunk |
| **vector database** | stores vectors with their text and quickly finds the ones closest to a question's vector (Qdrant here) |
| **hit rate at 5** | the share of test questions where a chunk containing the answer is among the top 5 results |
| **MRR** | mean reciprocal rank: 1 point if the answer is first, 1/2 if second, 1/3 if third, and so on; averaged |

**Meaning, not keywords.** Each square below is the cosine similarity of two of 20 sentences from 4 topics. The 4 topics form 4 dark squares. "The model memorised the training data…" and "Our network does well on the training set but badly on the test set" share almost no words but score 0.36, while "savings account at the bank" and "river bank" share a word but score only 0.27.

![Cosine similarity of 20 sentences](outputs/similarity_heatmap.png)

## How it works

```mermaid
flowchart LR
    A[50 Wikipedia<br/>articles] --> B[chunks of 200,<br/>500 or 1,000 tokens]
    B --> C[embedding model]
    C --> D[(Qdrant)]
    Q[question] --> E[same model,<br/>with a query instruction]
    E --> D
    D --> R[top 5 chunks]
```

- [get_data.py](get_data.py) downloads the 50 articles as plain text through the Wikipedia API, saves each revision id, and removes the "References" and "See also" lists.
- [src/chunking.py](src/chunking.py) cuts articles into token windows with 20% overlap. Each chunk keeps its character positions in the article, so it is easy to check whether it contains an answer. It also has the hand-written cosine similarity.
- [src/search.py](src/search.py) loads the models, builds the Qdrant collection and searches it.
- [src/evaluate.py](src/evaluate.py) runs all 6 setups (2 models × 3 sizes) on the 20 questions in [questions.json](questions.json).
- [notebooks/02_semantic_search.ipynb](notebooks/02_semantic_search.ipynb) walks through every step with outputs.

**How a hit is decided.** Each test question stores its article and the exact answer sentence. A result counts as a hit when a chunk from that article contains at least half of that sentence. This works for every chunk size, because it compares character positions, not chunk numbers. The questions avoid the article's own words: for example "randomly switching off neurons" for dropout, and "the ramp activation function" for ReLU.

## Results on 20 questions

| Model | Chunk tokens | Chunks | Hit rate at 5 | Hit rate at 1 | MRR | Chunks cut off | Seconds to embed |
|---|---|---|---|---|---|---|---|
| MiniLM (22M parameters) | 200 | 1,828 | 60% | 40% | 0.46 | 0% | 3.9 |
| MiniLM | 500 | 741 | 45% | 20% | 0.30 | 97% | 1.9 |
| MiniLM | 1,000 | 374 | 50% | 15% | 0.27 | 99% | 1.0 |
| Qwen3-Embedding (0.6B) | 200 | 1,828 | 85% | 45% | 0.59 | 0% | 30.3 |
| Qwen3-Embedding | 500 | 741 | 85% | 45% | 0.62 | 0% | 35.3 |
| Qwen3-Embedding | 1,000 | 374 | **90%** | 45% | **0.63** | 0% | 40.1 |

Embedding times are for the whole corpus (290,000 tokens) on an RTX 4060 laptop GPU.

- **The model matters more than the chunk size.** Qwen3-Embedding beats MiniLM by 25 to 40 points at every size. It is 27 times larger, newer, and adds a search instruction to each question. It is also about 10 times slower to embed, which is still only 30–40 seconds for this corpus.
- **Chunks longer than the model's limit are silently wasted.** MiniLM's limit is 256 of its tokens. Everything after that is ignored, and nothing warns you. That is why its hit rate drops from 60% to 45–50% with bigger chunks.
- **For Qwen3, 200, 500 and 1,000 tokens are a tie.** With 20 questions, one question is 5 points, so 85% against 90% is within noise. Smaller chunks are the better choice for answering questions: a 1,000-token chunk is about 750 words that a language model must then read to find one sentence. I'll use **500 tokens with Qwen3** for the RAG app in the next lab.
- **Half the misses are the right article, wrong passage.** Of Qwen3's 8 misses (across all sizes), 4 returned the correct article but a more general part of it. Others were one small fact inside a big chunk, such as the dropout patent sentence at the end of its article. Keyword search and a reranker, tested in the next lab, are aimed at exactly these.

## Limits

- **20 questions is a small test.** Each question is 5 points, so differences under 10 points shouldn't be read as real.
- **I wrote the questions myself,** with their answers in view. Real users ask vaguer questions, and some questions have no answer in the documents at all.
- **One tokenizer for all chunks.** Chunks are counted with the Qwen3 tokenizer so both models get the same chunks. MiniLM counts slightly more tokens for the same text, which is why 0.1% of its 200-token chunks were also cut off.
- **Wikipedia changes.** The revision ids are saved, but rerunning `get_data.py` later downloads the newest versions, so the numbers may shift a little.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). A GPU makes the Qwen3 model much faster but is not required. The models (about 1.3 GB) download from Hugging Face on first use.

```bash
uv sync                               # install the exact package versions
uv run pytest                         # 10 quick tests: no model, GPU or internet
uv run python get_data.py             # the 50 articles into data/ (not in git), about 3 minutes
uv run python -m src.evaluate         # all 6 setups on the 20 questions, about 2 minutes on a GPU
```

Then open the notebook in `notebooks/` to see every step.

## Data and licences

- **Wikipedia** article text, CC BY-SA 4.0, downloaded through the MediaWiki API. The 20 answer sentences in `questions.json` are short quotes from these articles.
- **all-MiniLM-L6-v2** (sentence-transformers) and **Qwen3-Embedding-0.6B** (Alibaba), both Apache 2.0.
- **Qdrant** client, Apache 2.0, used in local mode with no server.

## Tools

Python, sentence-transformers, Qdrant, NumPy, pandas, matplotlib, pytest, ruff and uv.
