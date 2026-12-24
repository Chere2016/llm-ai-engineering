# LLM and AI engineering

[![checks](https://github.com/Chere2016/llm-ai-engineering/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/llm-ai-engineering/actions/workflows/checks.yml)

The fourth track of my path to becoming a machine learning, computer vision and AI engineer. It covers building software on top of large language models: getting reliable structured output, search by meaning, answering from documents with citations, measuring quality, agents that use tools, and fine-tuning a small open model. Each lab compares a local open model with a hosted API, and measures speed, cost and quality.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Reliable structured output from LLMs](01-llm-structured-output) | JSON extraction from reviews checked by Pydantic with retries, streaming, token and cost logging, and a local model (Qwen3 4B on Ollama) compared with Gemini 3.1 Flash-Lite over 3 prompt styles | 300 of 300 answers valid; 96% sentiment accuracy for both, the 2 misses being doubtful labels; Gemini's slowest 5% took 6 to 17 s against under 0.9 s locally |
| [02. Semantic search: embeddings, chunk sizes and a vector database](02-embeddings-semantic-search) | 50 Wikipedia articles chunked at 200, 500 and 1,000 tokens, embedded with MiniLM and Qwen3-Embedding 0.6B, stored in Qdrant, and scored on 20 test questions | Qwen3-Embedding found the answer in the top 5 for 85–90% of questions at every chunk size; MiniLM reached 45–60% and got worse with longer chunks, because it silently cuts off 97–99% of them |
| [03. A RAG chat app with citations and refusals](03-rag-app) | Answers from 50 Wikipedia articles with Qwen3 4B, citing its sources; hybrid search (BM25 + embeddings with RRF) and a reranker; a score gate and prompt rules for "I don't know"; a Gradio chat that shows the sources | 39 of 40 answers correct with valid citations; all 10 out-of-scope questions refused; the answer passage in the top 5 for 95% of questions (80% with embeddings alone) and ranked first for 75% (42.5%) |
| [04. Evaluating a RAG app: an LLM judge, a hand check and a measured change](04-llm-evaluation) | The RAG app scored on 50 questions with MLflow GenAI evaluation: faithfulness, relevance, correctness and retrieval recall; Gemini as an LLM judge checked against 20 hand labels; every request traced; one change (a stricter prompt) measured before and after | Faithfulness 92% → 96% (fact questions 92.5% → 100%) with 27% shorter answers, but one new error on explain questions; the Gemini judge agreed with my labels 17 of 20 times, the local 4B judge only 10 of 20 |
| [05. Tool-using agents with guardrails and an MCP server](05-tool-using-agents-mcp) | A hand-written agent loop for Qwen3 4B (Ollama) and Gemini 3.1 Flash-Lite with four tools (safe calculator, Wikipedia, article search, notes), guardrails (step limit, input checks, confirmation before changing data), the article search as an MCP server, and 20 multi-step tasks checked in code | Gemini completed 17 of 20 tasks, the local 4B model 11 to 13; every failure read and explained (wrong pages from Wikipedia search for Gemini; wrong tool, made-up facts and skipped tools for the small model); no declined action ever ran |
| [06. Fine-tuning a small model with LoRA](06-lora-fine-tuning) | Qwen3-1.7B fine-tuned with QLoRA on 1,900 SQuAD v2 examples to answer only from a passage or say "I don't know"; base vs fine-tuned on 300 test questions and by an LLM judge; merged, converted to GGUF and run in Ollama | Exact match 50% → 76%; refuses 72% of unanswerable questions (base 27%), at the cost of 8% wrong refusals (base 2%); 7 minutes and 2.3 GB of GPU memory to train |

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and for the local models [Ollama](https://ollama.com). API keys are read from environment variables and never stored in the repo. The data is not in this repo; each lab's README says how to get it.

## Tools

Python, Ollama, Google Gen AI SDK, MCP Python SDK, MLflow, Hugging Face transformers, peft and trl, llama.cpp, Pydantic, sentence-transformers, Qdrant, rank-bm25, Gradio, pandas, matplotlib, pytest, GitHub Actions and uv.
