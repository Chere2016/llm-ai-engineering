# A RAG chat app: answers from documents, with citations and refusals

A chat page that answers questions from 50 Wikipedia articles about machine learning, cites the passages it used, and says "I don't know" when the articles don't hold the answer. Everything runs locally: **Qwen3 4B** (through Ollama) writes the answers, **Qwen3-Embedding** and **BM25** search the articles, and the **bge reranker** sorts the results. Each part is measured on 40 test questions and 10 questions the articles can't answer.

**Result:** **39 of 40 answers were correct**, every answer cited a real source, and **all 10 out-of-scope questions were refused**, including traps close to the topic such as "How many parameters does GPT-5 have?". Hybrid search with a reranker found the answer passage for **95%** of questions and ranked it **first for 75%**, against 80% and 42.5% for embeddings alone.

![The chat page: an answer with cited sources, and a refusal](outputs/chat_app.png)

## The basics

| Word | Meaning |
|---|---|
| **RAG** | retrieval-augmented generation: search your documents first, put the best passages in the prompt, and let the model answer from them instead of from memory |
| **chunk** | a 500-token piece of an article; the unit that is searched and shown as a source |
| **citation** | a source number like [2] after a sentence, so the reader (and code) can check the claim |
| **dense search** | search with embeddings: finds passages with a similar *meaning* |
| **BM25** | classic keyword search: scores passages by shared words, with rare words counting more |
| **hybrid search** | runs both and merges the two ranked lists |
| **RRF** | reciprocal rank fusion: each list gives a passage 1 / (60 + rank) points; uses ranks, so different score scales don't matter |
| **reranker** | a cross-encoder that reads the question and a passage *together* and scores how well the passage answers it. Accurate but slow, so it only reorders the top 20 |
| **hit rate at 5** | share of questions where the passage holding the answer is in the 5 sources |

## How it works

```mermaid
flowchart LR
    Q[question] --> D[dense search<br/>Qwen3-Embedding + Qdrant]
    Q --> K[keyword search<br/>BM25]
    D --> F[RRF: merge<br/>top 20]
    K --> F
    F --> R[bge reranker<br/>keeps top 5]
    R --> G{best score<br/>below 0.05?}
    G -- yes --> N["I don't know"]
    G -- no --> L[Qwen3 4B<br/>prompt with sources 1-5]
    L --> A[answer with citations]
```

- [src/retrieval.py](src/retrieval.py) builds the index (741 chunks of 500 tokens with 100 overlap) and has all the search modes.
- [src/rag.py](src/rag.py) builds the prompt, calls the model with streaming at temperature 0, and reads the citations.
- [src/evaluate.py](src/evaluate.py) measures the retrieval and the answers.
- [app.py](app.py) is the Gradio chat page.
- [notebooks/03_rag_app.ipynb](notebooks/03_rag_app.ipynb) walks through every step with outputs.

**Two lines of defence against made-up answers:**

1. **The prompt:** use only the sources, cite them after every sentence, and if they don't contain the answer, reply exactly "I don't know based on these articles."
2. **A gate:** if the reranker's best score is below 0.05, nothing relevant was found, and the app refuses without calling the model.

## Results

**Search** (40 questions, each with its exact answer sentence in one article; a hit means a source contains that sentence):

| Search mode | Answer in the top 5 | Answer is the first result | MRR |
|---|---|---|---|
| Dense (embeddings) | 80% | 42.5% | 0.58 |
| Keyword (BM25) | 85% | 67.5% | 0.75 |
| Hybrid (RRF) | 92.5% | 65% | 0.74 |
| Dense + bge reranker | 90% | 72.5% | 0.80 |
| **Hybrid + bge reranker** | **95%** | **75%** | **0.83** |
| Hybrid + small MiniLM reranker | 92.5% | 55% | 0.69 |

![Search results by mode](outputs/retrieval.png)

**Answers** (full pipeline on the 40 questions plus 10 it can't answer; I also read all 50 answers):

| Check | Result |
|---|---|
| Correct: the key fact (such as "Minitab" or "15%") is in the answer | 39 of 40 |
| Answers that cite a source / with every citation valid | 39 of 39 / 39 of 39 |
| Cite the chunk that holds the answer sentence | 36 of 39 (the other 3 cite chunks that state the same fact) |
| Out-of-scope questions refused | 10 of 10 (6 by the gate, 4 by the model) |
| Median time per answer on the RTX 4060 | 4.4 s (2,670 tokens in, 40 out) |

**What I found**

- **The two searches fail on different questions.** Embeddings missed "a thesis written in German in 1991" and "Collins Dictionary word of the year". Keywords missed "lawyers fined for court cases a chatbot made up", because the article says "fictitious precedents". Hybrid search found all of these.
- **The reranker mostly improves the order.** It raises "the answer is the first result" from 65% to 75%. But the reranker matters: the small MiniLM reranker made the order worse (55%). For one question, bge pushed the answer out of the top 5.
- **The gate only handles easy cases.** Far-off questions ("capital of Australia") score below 0.013 and are stopped by the gate. The close traps (GPT-5, LoRA learning rates, the 2024 Turing Award) score 0.12–0.49, inside the range of real questions, so only the model can refuse them, and it did, every time.
- **When search fails, the model refuses.** The one wrong result is a question whose passage no search mode found. The model said "I don't know" instead of guessing.
- **A key-word check isn't enough.** One answer counted as correct ("skip-gram") added a wrong sentence from the model's own memory: it described skip-gram as predicting a word from its context, which is the opposite variant (CBOW). Measuring whether every claim is supported by the sources (faithfulness) is the next lab.

## Limits

- **40 + 10 questions,** all written by me, with the answers in view. One question is 2.5 points.
- **The gate value (0.05)** was chosen after looking at the scores of these same 50 questions.
- **Each question is answered alone.** The chat doesn't use earlier messages, so a follow-up like "and when was that?" won't work.
- **"Correct" is checked by a key word plus my own reading,** not by a stricter automatic judge.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct`, and ideally an NVIDIA GPU: all three models run together on an 8 GB laptop GPU. The embedding model and the rerankers (about 3.5 GB) download from Hugging Face on first use.

```bash
uv sync                                    # install the exact package versions
uv run pytest                              # 14 quick tests with a fake model: no GPU, Ollama or internet
uv run python get_data.py                  # the 50 Wikipedia articles into data/ (not in git), about 3 minutes
uv run python -m src.retrieval             # chunk, embed and index them (about 1 minute)
uv run python -m src.evaluate retrieval    # the search table
uv run python -m src.evaluate answers      # the 50 answers (about 4 minutes)
uv run python app.py                       # the chat page at http://127.0.0.1:7860
```

Only one program can open the Qdrant folder at a time, so close the notebook before starting the app.

## Data and licences

- **Wikipedia** article text, CC BY-SA 4.0. The answer sentences in `questions.json` are short quotes from it.
- **Qwen3 4B Instruct** and **Qwen3-Embedding-0.6B** (Alibaba), **bge-reranker-v2-m3** (BAAI), **ms-marco-MiniLM-L6-v2**: all Apache 2.0.
- **Qdrant** client, **rank-bm25** and **Gradio**: Apache 2.0.

## Tools

Python, Ollama, sentence-transformers, Qdrant, rank-bm25, Gradio, pandas, matplotlib, pytest, Playwright (for the screenshot), ruff and uv.
