# Reliable structured output from LLMs: a local model vs an API

Turning free-text product reviews into checked JSON (sentiment, product, main complaint) with two LLMs: **Qwen3 4B** running on my laptop GPU through Ollama, and **Gemini 3.1 Flash-Lite** through Google's API. Every answer is validated by a Pydantic schema and retried on error; every call is logged with its tokens, cost and time.

**Result:** **300 of 300 extractions passed the schema** (2 models × 3 prompt styles × 50 labelled reviews). Both models reached **96% sentiment accuracy**, and the only 2 misses are doubtful labels. Typical speed was the same (about 0.6 s per review), but **Gemini's slowest 5% took 6 to 17 s against under 0.9 s locally**: 11% of its calls timed out or got a server error and were retried. Gemini would cost about **$0.11 per 1,000 reviews**.

![Speed and tokens per review](outputs/comparison.png)

## The basics

| Word | Meaning |
|---|---|
| **LLM** | large language model: predicts the next piece of text, one token at a time |
| **token** | a piece of a word (about 4 characters of English). APIs charge per token, in and out |
| **system prompt** | standing instructions for the whole conversation: role, rules, format |
| **few-shot** | putting a few worked examples in the prompt, so the model copies the pattern |
| **temperature** | how random the choice of the next token is: 0 = always the most likely (repeatable), 1 = varied |
| **structured output** | the model answers in a fixed format (here JSON) that code can read |
| **Pydantic** | a Python library that checks data against a class: right fields, right types, allowed values |
| **constrained decoding** | the server only lets the model write tokens that keep the JSON valid for the schema |
| **streaming** | receiving the answer piece by piece while it is written |
| **latency, p95** | time per request; p95 = the time that 95% of requests stay under (the slow tail) |

## How it works

[src/llm.py](src/llm.py) gives both models one interface: `chat()` for a whole answer and `stream()` for pieces. Each returns the text, input and output tokens, seconds and cost.

[src/extract.py](src/extract.py) defines the schema and the retry loop:

```python
class ReviewInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no extra fields
    sentiment: Literal["positive", "negative"]  # only these two words
    product: str = Field(min_length=1, max_length=60)
    complaint: str | None = Field(max_length=200)  # null if there is none
```

Ask → check with `ReviewInfo.model_validate` → if it fails, send the model its own answer plus the error message, and ask again (at most 2 retries).

Three prompt styles were compared: **zero-shot** (instructions only), **few-shot** (two worked examples first, one of them a mixed review), and **schema** (few-shot plus the JSON schema sent to the API, so both Ollama and Gemini use constrained decoding).

## Results on 50 labelled reviews

[src/compare.py](src/compare.py), 50 reviews from `amazon_polarity` (25 positive, 25 negative, labels from the star rating).

| Model | Style | Valid first try | Sentiment accuracy | Input / output tokens per review | Median s | p95 s | USD per 1,000 reviews |
|---|---|---|---|---|---|---|---|
| Qwen3 4B (local) | zero-shot | 100% | 96% | 194 / 35 | 0.71 | 0.90 | 0 |
| Qwen3 4B (local) | few-shot | 100% | 96% | 325 / 26 | 0.63 | 0.75 | 0 |
| Qwen3 4B (local) | schema | 100% | 96% | 325 / 28 | 0.68 | 0.83 | 0 |
| Gemini 3.1 Flash-Lite | zero-shot | 100% | 96% | 186 / 35 | 0.67 | 5.64 | 0.100 |
| Gemini 3.1 Flash-Lite | few-shot | 100% | 96% | 299 / 25 | 0.49 | 16.20 | 0.113 |
| Gemini 3.1 Flash-Lite | schema | 100% | 96% | 299 / 25 | 0.66 | 17.10 | 0.113 |

- **The format was never the problem.** Every answer was valid on the first try, so the retry loop never fired in this run (the tests check that it works). Constrained decoding turns "every time so far" into a **guarantee** at no extra cost, so it's the safe default.
- **The 2 misses are the labels.** Both models, in every style, miss the same two reviews. One is labelled negative but reads as praise ("A historical gem… worth the price"); the other is labelled positive but complains ("pretty small… a blanket would work just as well"). Star ratings and text don't always agree.
- **Few-shot trades input for output.** The examples add about 110 input tokens per call, but answers get shorter and more consistent (35 → 25 tokens). With Gemini's prices (output 6 times dearer than input), the cost only rises from $0.100 to $0.113 per 1,000.
- **The difference is reliability.** During the run, 16 of 150 Gemini calls (11%) hit a timeout or a 504 server error. In my first run, one stuck request blocked the program for over 10 minutes, because no timeout was set. The client now has a 15 s timeout, retries with backoff, and a pace of one call per 4.2 s for the free tier's limit of 15 requests per minute.

**Other prompt effects** (in the [notebook](notebooks/01_structured_output.ipynb)): at temperature 0 the local model named a coffee shop the same way 8 times out of 8; at temperature 1.0 it gave 5 different names in 8 tries. A system prompt ("explain to a 10-year-old") changed the style of the answer without changing the question. With streaming, the first words arrived after 0.33–0.46 s, while the whole answer took 0.74–1.25 s.

## When I'd use which

- **Local model** for private data, high volume, or predictable speed: no per-call cost and no network. You need a GPU and must run it yourself.
- **API model** to start quickly, for occasional use, or when you need a bigger model than the laptop can hold. Always add timeouts, retries and a rate limit, and log the cost per call.

**Limits.** Only sentiment has a true label; products and complaints were checked by reading a sample, not scored. 50 reviews is small: 96% means 48 of 50. The Gemini timing reflects one afternoon on the free tier.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct`, and a Gemini API key from [Google AI Studio](https://aistudio.google.com) in the `GEMINI_API_KEY` environment variable (never in a file in the repo).

```bash
uv sync                                  # install the exact package versions
uv run pytest                            # 10 quick tests with a fake model: no network, GPU or key
uv run python get_data.py                # 50 labelled reviews into data/ (not in git)
uv run python src/stream_demo.py         # stream an answer in the terminal
uv run python src/compare.py             # the 300 extractions and the table (about 15 minutes)
```

## Data and licences

- **amazon_polarity** (Zhang, Zhao and LeCun, 2015) from Hugging Face, Apache 2.0, read through the free datasets-server API.
- **Qwen3 4B Instruct** by Alibaba, Apache 2.0, run with Ollama. **Gemini** is used under Google's API terms. Prices from the Gemini API pricing page, read on 24 December 2026.

## Tools

Python, Ollama, Google Gen AI SDK, Pydantic, pandas, matplotlib, pytest, ruff and uv.
