# Evaluating a RAG app: an LLM judge, a hand check and a measured change

How do you know an LLM app works, and that a change made it better? This lab evaluates the RAG chat app from the previous lab (Qwen3 4B answering from 50 Wikipedia articles) on **50 test questions with reference answers**. It scores faithfulness, relevance, correctness and retrieval recall with **MLflow GenAI evaluation**, uses **Gemini 3.1 Flash-Lite as an LLM judge**, **checks 20 of its judgments by hand**, **traces every request** step by step, and measures **one change**: a stricter system prompt.

**Result:** the stricter prompt raised faithfulness from **92% to 96%** (fact questions: **92.5% to 100%**) and made answers **27% shorter**, with no loss in correctness (99%). It also caused one new error on the longer "explain" questions (90% to 80%). The Gemini judge agreed with my hand labels on **17 of 20** judgments and caught every real error; the local Qwen3 4B judge agreed on only **10 of 20** and caught none.

![Faithfulness before and after the prompt change, and answer length](outputs/before_after.png)

## The basics

| Word | Meaning |
|---|---|
| **test set** | fixed questions with reference answers, run again after every change, so results can be compared |
| **faithfulness** | every claim in the answer is stated in the retrieved sources. An unfaithful claim is a **hallucination**, even if it happens to be true |
| **relevance** | the answer addresses the question that was asked |
| **correctness** | the answer has the key facts of the reference answer (correct = 1, partial = 0.5, wrong = 0) |
| **retrieval recall** | one of the 5 sources holds the sentence the answer comes from (checked in code, no LLM) |
| **LLM as a judge** | a second model grades the answers, here with a fixed JSON schema: unsupported claims and reasoning first, then the grades |
| **hand check** | a human labels a sample of judgments, to measure how often the judge is right |
| **trace / span** | a record of one request; each step (search, rerank, generate) is a span with its inputs, outputs and time |

## How it works

```mermaid
flowchart LR
    T[50 questions<br/>+ reference answers] --> E[mlflow.genai.evaluate]
    E --> A["RAG app (traced)<br/>search → rerank → generate"]
    A --> S1[retrieval recall<br/>code]
    A --> S2[Gemini judge<br/>faithful, relevant, correct]
    A --> S3[local Qwen3 judge<br/>same prompt]
    S1 --> R[results per question<br/>+ MLflow run]
    S2 --> R
    S3 --> R
```

- [questions.json](questions.json): 40 **fact** questions from the RAG lab and 10 new **explain** questions ("Why does batch normalization help training?"), each with a reference answer.
- [src/pipeline.py](src/pipeline.py): the RAG app with MLflow tracing (retriever, reranker, chat-model and chain spans) and the two system prompts.
- [src/judge.py](src/judge.py): the judge prompt and schema, the Gemini judge (paced to the free tier's 15 calls a minute, with retries) and the local judge.
- [src/evaluate.py](src/evaluate.py): runs the evaluation for one prompt version and saves the tables in [outputs/results](outputs/results).
- [notebooks/04_llm_evaluation.ipynb](notebooks/04_llm_evaluation.ipynb): the walk-through, from one trace to the hand check.

Every request is traced. The model writing the answer takes almost all the time: here 7.7 of 8.2 seconds.

![One trace in the MLflow page: search, rerank and generate, with inputs, outputs and times](outputs/mlflow_trace.png)

## Results

**The one change.** Version 1's unfaithful answers all had an extra sentence from the model's memory ("This is because..."). Version 2 of the system prompt says: answer only what is asked, no explanations or background, and leave out any fact the sources don't state. Nothing else changed.

| | v1: original prompt | v2: stricter prompt |
|---|---|---|
| Faithfulness (Gemini judge) | 92% | **96%** |
| Faithfulness, 40 fact questions | 92.5% | **100%** |
| Faithfulness, 10 explain questions | **90%** | 80% |
| Correctness / relevance | 99% / 100% | 99% / 100% |
| Retrieval recall | 96% | 96% |
| Answer length | 56 tokens | **41 tokens** |
| Time per answer (RTX 4060) | 9.4 s | **8.8 s** |

**The hand check.** I read 20 answers with their sources and labelled each faithful or not. The sample is every answer either judge flagged (13) plus 7 random answers both judges passed, so it is harder than average.

| Judge | Agrees with me | Real errors caught | False alarms |
|---|---|---|---|
| **Gemini 3.1 Flash-Lite** | **17 of 20 (85%)** | **3 of 3** | 3 |
| Qwen3 4B (local, the model that wrote the answers) | 10 of 20 (50%) | 0 of 3 | 7 |

The hand labels are in [outputs/results/hand_check.csv](outputs/results/hand_check.csv), each with the reason.

**What I found**

- **The stricter prompt fixed the fact answers but caused a new error.** Asked to be brief, the model merged two sources into one sentence: "regularization techniques such as dropout add a penalty term". That is true of regularization, not of dropout. Making a model shorter can create new mistakes when it squeezes facts together.
- **The Gemini judge is strict, not lenient.** Its 3 mistakes were false alarms. In each, the answer cited the wrong source number, but another source said the same thing. It never passed a real error.
- **A small model is a poor judge of its own answers.** The local judge often listed the whole answer as "unsupported", even when the source says it word for word ("John Rupert Firth said that a word is known by the company it keeps"). It also missed every real error. At first it returned broken JSON for 32 of 50 answers, because it wrote 2,000-character reasons and ran out of tokens. A length limit in the JSON schema fixed that.
- **With the hand labels, the real numbers are a bit better for both versions:** 2 real errors in v1 (96%) and 1 in v2 (98%).

## Limits

- **50 questions.** The overall difference is 2 answers, which could partly be chance: the judge itself is not perfectly repeatable. The fact-question result (3 errors to 0) and the shorter answers are the clear effects.
- **I wrote the questions and the hand labels myself,** and one person's labels are not a gold standard.
- **The 20 hand-checked judgments are mostly flagged ones,** so 85% is the agreement on hard cases, not a random sample.
- **Faithfulness only.** I hand-checked the faithfulness grades, not relevance or correctness.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct`, an NVIDIA GPU with 8 GB or more, and a free [Gemini API key](https://aistudio.google.com/apikey) in the `GEMINI_API_KEY` environment variable. The key is read from the environment and never stored in a file.

```bash
uv sync                                    # install the exact package versions
uv run pytest                              # 22 quick tests with fake models: no GPU, Ollama, internet or key
uv run python get_data.py                  # the 50 Wikipedia articles into data/ (not in git), about 3 minutes
uv run python -m src.retrieval             # chunk, embed and index them (about 1 minute)
uv run python -m src.evaluate v1           # 50 answers, each graded by both judges (about 25 minutes)
uv run python -m src.evaluate v2           # the same with the stricter prompt
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # runs and traces at http://127.0.0.1:5000
```

The MLflow database (`data/mlflow.db`) and `mlruns/` are made by the runs and are not in git.

## Data and licences

- **Wikipedia** article text, CC BY-SA 4.0. The reference answers in `questions.json` are based on it.
- **Qwen3 4B Instruct**, **Qwen3-Embedding-0.6B** (Alibaba) and **bge-reranker-v2-m3** (BAAI): Apache 2.0.
- **Gemini 3.1 Flash-Lite** through the Gemini API free tier, under Google's API terms.

## Tools

Python, MLflow (GenAI evaluation and tracing), Google Gen AI SDK, Ollama, Pydantic, sentence-transformers, Qdrant, rank-bm25, pandas, matplotlib, pytest, Playwright (for the screenshot), ruff and uv.
