# Tool-using agents: a hand-written agent loop, guardrails and an MCP server

An agent that answers multi-step questions by calling tools: a safe **calculator**, live **Wikipedia search**, **search in 50 machine-learning articles** (the RAG lab's hybrid search with a reranker), and **saving a note**, which needs the user's OK. The agent loop is written by hand, without an agent framework, for a local model (**Qwen3 4B** on Ollama) and an API model (**Gemini 3.1 Flash-Lite**). The article search is also offered as an **MCP server** that other AI apps can connect to. Both agents were run on **20 multi-step tasks**, checked in code, and every failure was read and explained.

**Result:** the **Gemini agent completed 17 of 20 tasks**. All 3 failures came from Wikipedia search returning the wrong pages, after which a guardrail stopped the agent. The **local Qwen3 4B agent completed 11 to 13** (two runs). It mostly failed by picking the wrong tool, answering from memory or skipping the calculator. The guardrails held in every run: a declined note was never saved, the impossible task ("delete all the files") ran no tools, and no run went past 8 model calls.

![Tasks done out of 20](outputs/tasks_done.png)

## The basics

| Word | Meaning |
|---|---|
| **agent** | a language model in a loop that can act: it asks for a tool, our code runs it, the result goes back, and it decides the next step |
| **tool** | a Python function the model may ask for. The model only sees its name, a description and a JSON schema of its arguments |
| **function calling** | the API feature that lets a model reply with "call this tool with these arguments" instead of text |
| **guardrail** | a limit that keeps an agent safe: a step limit, input checks, a confirmation before actions that change data |
| **MCP** | Model Context Protocol: a standard way for any AI app to discover and call tools that live in another program |
| **MCP server / client** | the server offers tools; the client (an AI app) lists them and calls them, here over stdin/stdout |

## How it works

```mermaid
flowchart LR
    T[task] --> C{input check}
    C -- too long / empty --> X[refused]
    C --> M[model<br/>Qwen3 4B or Gemini]
    M -- asks for a tool --> V[check arguments<br/>Pydantic]
    V --> D{changes data?}
    D -- yes --> U[ask the user]
    U -- no --> R[result: declined]
    U -- yes --> E[run the tool]
    D -- no --> E
    E --> R2[result, cut to a max length]
    R --> M
    R2 --> M
    M -- text, no tool --> A[final answer]
    M -. 8 calls or the same call 3 times .-> S[stop]
```

- [src/tools.py](src/tools.py): the four tools, their argument schemas (Pydantic), and `run_tool`, which checks the arguments, runs the tool and turns errors into text the model can read.
- [src/agent.py](src/agent.py): the loop for Ollama and for Gemini, with the guardrails.
- [src/mcp_server.py](src/mcp_server.py): the MCP server with `search_ml_articles` and `calculate`. `save_note` is left out on purpose, because a server can't ask a person to confirm.
- [src/mcp_client_demo.py](src/mcp_client_demo.py): starts the server as a separate program, lists its tools and calls them.
- [tasks.json](tasks.json) and [src/evaluate.py](src/evaluate.py): the 20 tasks, each with the expected facts, and the checks in code.
- [notebooks/05_tool_using_agents.ipynb](notebooks/05_tool_using_agents.ipynb): the walk-through, from one tool call to the failure analysis.

**The calculator never uses Python's `eval`**, which would run any code the model writes. It reads the expression as a syntax tree and allows only numbers, operators, brackets and a few maths functions.

## Results

**20 tasks**, each needing 1 to 4 tool calls: look up a fact, then another, then calculate. Two test the confirmation (the user approves one note and declines another), and one asks for something no tool can do. A task succeeds when the answer contains the expected facts (for example `116` or `Helsinki`), the note was saved or not as the user decided, and the impossible task used no tools.

| | Gemini 3.1 Flash-Lite | Qwen3 4B (local) |
|---|---|---|
| **Tasks done** | **17 of 20** | 11 of 20 (first run: 13) |
| Tool calls per task | 3.6 | 1.6 |
| Model calls per task | 4.2 | 2.4 |
| Median time per task | 54 s (free tier: 15 calls a minute) | **4 s** |

**Why tasks failed** (I read every failed run; the labels are in [outputs/results/failures.csv](outputs/results/failures.csv)):

| Cause | Gemini | Qwen3 4B | Example |
|---|---|---|---|
| Search returned the wrong pages, then a guardrail stopped it | 3 | | "Yann LeCun birthplace" returned CERN and Peter Higgs |
| Wrong tool | | 4 | searched Wikipedia for "dropout patent" and got the TV series *The Dropout* |
| Made up a fact | | 2 | "Bengio was born in Canada" (he was born in Paris) |
| Skipped a tool | | 2 | divided 540 by 175 in its head: 3.07 instead of 3.09 |
| Search found nothing, gave up | | 1 | Wikipedia had no result for "Seppo Linnainmaa nationality" |

**What I found**

- **The small model gives up or guesses; the larger one keeps trying.** Gemini made more than twice as many tool calls per task, and none of its failures came from a made-up fact. Qwen3 4B often stopped after one bad search result, or filled the gap from memory.
- **The tools matter as much as the model.** Every Gemini failure came from Wikipedia's full-text search returning the wrong article. A tool that opens a page by its exact title would likely fix all three.
- **Guardrails need a graceful exit.** When the step limit or the repeated-call stop ended a run, the user got no answer at all. A better agent would ask the model for a final answer with what it found so far.
- **Running against live services breaks things.** Wikipedia's rate limit (HTTP 429) broke 4 searches in the first local run, so the tool now waits and retries. Gemini's free tier was overloaded (HTTP 503) for 3 tasks, which I ran again (`python -m src.evaluate gemini 9 10 11`).
- **The same agent gives different results run to run** (13 then 11 of 20), because live search results change. A single run of 20 tasks is a rough measure.

## Limits

- **20 tasks, written by me,** with the answers known in advance. One task is 5 points.
- **The checks look for key facts in the answer** (such as "116"). An answer could contain the number for a wrong reason; I read the failed runs, not every passed one.
- **Wikipedia is live,** so results can change from day to day.
- **No agent framework,** on purpose: frameworks such as LangGraph or the OpenAI Agents SDK add memory, retries and tracing, but hide the loop this lab is about.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct`, an NVIDIA GPU for the article search and the local model, and for the Gemini agent a free [Gemini API key](https://aistudio.google.com/apikey) in `GEMINI_API_KEY` (read from the environment, never stored in a file). The embedding model and the reranker (about 2.5 GB) download from Hugging Face on first use.

```bash
uv sync                                   # install the exact package versions
uv run pytest                             # 20 quick tests with fake models and tools: no GPU, Ollama, internet or key
uv run python get_data.py                 # the 50 Wikipedia articles into data/ (not in git), about 3 minutes
uv run python -m src.retrieval            # chunk, embed and index them (about 1 minute)
uv run python -m src.mcp_client_demo      # start the MCP server, list its tools and call them
uv run python -m src.evaluate local       # the 20 tasks with Qwen3 4B (about 3 minutes)
uv run python -m src.evaluate gemini      # the 20 tasks with Gemini (about 25 minutes on the free tier)
```

To use the MCP server from another MCP client, configure it to start `uv run python -m src.mcp_server` in this folder (stdio transport). Only one program can open the article index at a time.

## Data and licences

- **Wikipedia** text (the 50 articles and live search results), CC BY-SA 4.0.
- **Qwen3 4B Instruct**, **Qwen3-Embedding-0.6B** (Alibaba) and **bge-reranker-v2-m3** (BAAI): Apache 2.0.
- **Gemini 3.1 Flash-Lite** through the Gemini API free tier, under Google's API terms.
- **MCP Python SDK**: MIT.

## Tools

Python, Ollama, Google Gen AI SDK, MCP Python SDK, Pydantic, sentence-transformers, Qdrant, rank-bm25, pandas, matplotlib, pytest, ruff and uv.
