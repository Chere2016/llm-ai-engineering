# LLM and AI engineering

[![checks](https://github.com/Chere2016/llm-ai-engineering/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/llm-ai-engineering/actions/workflows/checks.yml)

The fourth track of my path to becoming a machine learning, computer vision and AI engineer. It covers building software on top of large language models: getting reliable structured output, search by meaning, answering from documents with citations, measuring quality, agents that use tools, and fine-tuning a small open model. Each lab compares a local open model with a hosted API, and measures speed, cost and quality.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Reliable structured output from LLMs](01-llm-structured-output) | JSON extraction from reviews checked by Pydantic with retries, streaming, token and cost logging, and a local model (Qwen3 4B on Ollama) compared with Gemini 3.1 Flash-Lite over 3 prompt styles | 300 of 300 answers valid; 96% sentiment accuracy for both, the 2 misses being doubtful labels; Gemini's slowest 5% took 6 to 17 s against under 0.9 s locally |

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and for the local models [Ollama](https://ollama.com). API keys are read from environment variables and never stored in the repo. The data is not in this repo; each lab's README says how to get it.

## Tools

Python, Ollama, Google Gen AI SDK, Pydantic, pandas, matplotlib, pytest, GitHub Actions and uv.
