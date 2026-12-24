# Fine-tuning a small model with LoRA: answer from the passage, or say "I don't know"

A small open model (**Qwen3-1.7B**) fine-tuned with **QLoRA** on a laptop GPU for one job: answer a question with a short phrase copied from a given passage, or reply exactly "I don't know" when the passage doesn't contain the answer. This is the behaviour a RAG app needs, and prompting alone doesn't get it from a small model. The model is measured before and after on 300 test questions from different articles, graded again by an LLM judge, then **exported to GGUF and run in Ollama**.

**Result:** exact match rose from **50.3% to 75.7%**. The model now says "I don't know" for **72%** of the questions without an answer, up from **27%**, and it also answers the others better (F1 **78.9 → 84.7**). The cost: it wrongly refuses **8%** of answerable questions (base: 2%). Training took **7 minutes** and **2.3 GB** of GPU memory, and changed **1% of the weights** (a 35 MB adapter).

![Base vs fine-tuned on 300 test questions](outputs/before_after.png)

## The basics

| Word | Meaning |
|---|---|
| **fine-tuning** | training an existing model a little more, on examples of the exact job you want. Prompting and RAG change what the model reads; fine-tuning changes the model |
| **LoRA** | low-rank adaptation: the original weights W stay frozen; next to each big weight matrix two thin matrices A and B are trained, and the layer uses W + B·A. With rank 16 that is about 1% of the weights |
| **adapter** | the trained A and B matrices, saved on their own (35 MB here), used on top of the unchanged base model |
| **QLoRA** | LoRA with the frozen base model stored in 4-bit (NF4) instead of 16-bit, so it needs about a quarter of the memory |
| **loss** | how surprised the model is by the right answer; training lowers it. Here it is counted on the answer only, not the passage |
| **held-back examples** | examples not trained on; if their loss goes up while the training loss goes down, the model is overfitting (memorising) |
| **exact match / F1** | the official SQuAD scores: same words after removing case, punctuation and "a/an/the", or how much the words overlap |
| **GGUF** | the single-file model format of llama.cpp and Ollama; q8_0 means each weight stored in 8 bits |

## How it works

```mermaid
flowchart LR
    D[SQuAD v2<br/>2,000 train / 300 test] --> B[base Qwen3-1.7B<br/>answers 300 questions]
    D --> T[QLoRA training<br/>4-bit base + rank-16 adapter]
    T --> F[fine-tuned model<br/>answers the same 300]
    B --> E[scores + Gemini judge]
    F --> E
    T --> M[merge adapter<br/>into the weights]
    M --> G[GGUF q8_0<br/>1.8 GB]
    G --> O[Ollama]
```

- [get_data.py](get_data.py): 2,000 training examples from 44 Wikipedia articles and 300 test examples from 9 other articles, about a third with no answer in their passage (SQuAD v2, through Hugging Face's datasets-server).
- [src/task.py](src/task.py): the prompt (Qwen3's chat template, thinking switched off) and the scores.
- [src/generate.py](src/generate.py): answers the test questions with the base or the fine-tuned model.
- [src/train.py](src/train.py): QLoRA training with Hugging Face transformers, peft and trl.
- [src/judge.py](src/judge.py): Gemini grades 30 answers of each model, the method from the [evaluation lab](../04-llm-evaluation).
- [src/export.py](src/export.py): merges the adapter, converts to GGUF with llama.cpp's script, creates the Ollama model and checks it.
- [notebooks/06_lora_fine_tuning.ipynb](notebooks/06_lora_fine_tuning.ipynb): the walk-through with all results.

**Training settings:** rank 16, alpha 32, dropout 0.05, adapters on all linear layers; 1 epoch over 1,900 examples (100 held back), batch 16 (4 × 4 gradient accumulation), learning rate 2e-4 with cosine decay and 5% warm-up, bfloat16, gradient checkpointing.

![Training loss: training examples and 100 held-back examples](outputs/training_loss.png)

The loss falls fast in the first 20 steps (the model learns the format), then slowly. The held-back loss keeps falling with it, so there is no sign of overfitting.

## Results

**300 test questions** (150 without an answer), greedy decoding:

| | Base Qwen3-1.7B | Fine-tuned |
|---|---|---|
| Exact match | 50.3% | **75.7%** |
| F1 | 52.8 | **78.3** |
| F1, questions with an answer | 78.9 | **84.7** |
| "I don't know" when there is no answer | 26.7% | **72.0%** |
| "I don't know" when there is an answer | **2.0%** | 8.0% |
| Time per answer (batches of 8, RTX 4060) | 0.08 s | 0.13 s |

**Gemini 3.1 Flash-Lite as judge** (the same 30 questions for both models, 17 of them without an answer):

| | Base | Fine-tuned |
|---|---|---|
| Correct (partial = half) | 56.7% | **90.0%** |
| Faithful to the passage | 73.3% | **93.3%** |
| Concise | 100% | 100% |

**In Ollama:** the merged model as an 8-bit GGUF file is 1.8 GB. It gave the same answer as the Python model on **26 of 30** test questions; the other 4 differ slightly ("the 10th and 11th centuries" instead of "10th and 11th centuries").

**What I found**

- **The base model knows how to read, not when to stop.** With an answer in the passage it was already good (F1 79). Without one, it picked something plausible: "Who did King Charles III swear fealty to?" got "Rollo", when the passage says Rollo swore fealty to Charles. SQuAD v2 writes these questions on purpose to look answerable. The system prompt's rule ("if the passage does not contain the answer, reply exactly: I don't know") was not enough.
- **Fine-tuning taught the refusal with 1,900 examples and 7 minutes.** It also improved the normal answers, because the model learned SQuAD's style of short spans.
- **More refusing has a price.** Wrong refusals went from 2% to 8% (from 3 to 12 of 150 answerable questions). For a RAG app that is often the right trade, since "I don't know" is safer than a made-up answer, but it must be measured and reported.
- **Ollama uses the chat template inside the GGUF file,** not the one in my Modelfile. With Qwen3's template it first "thinks", and the first check gave 0 of 30 matching answers. Calling it with `think=False` fixed it.

## Limits

- **One task, one dataset.** The test passages come from different articles but the same dataset and style (SQuAD v2's validation split). Real RAG passages are longer and messier.
- **The base model may have seen SQuAD** during pre-training. That would help both models the same way.
- **One training run.** I did not try other ranks, learning rates or data sizes.
- **No stronger prompting baseline.** Few-shot examples in the prompt might close part of the gap, and they would cost no training.
- **30 judged questions** per model.

## Model card (draft)

**Model:** a LoRA adapter for [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), plus an 8-bit GGUF of the merged model for Ollama and llama.cpp.
**Intended use:** short extractive answers to questions about a given English passage, with "I don't know" when the passage lacks the answer; for learning and experiments, for example as the answer step of a RAG prototype.
**Not for:** open questions without a passage, long or reasoned answers, other languages, or decisions that matter without a person checking.
**Training data:** 1,900 examples from the SQuAD v2 training split (CC BY-SA 4.0), 36% of them unanswerable.
**Evaluation:** 300 SQuAD v2 validation examples from 9 articles not used in training: exact match 75.7, F1 78.3, refuses 72% of unanswerable questions, wrongly refuses 8% of answerable ones.
**Known limits:** still answers 28% of unanswerable questions; refuses some answerable ones; tested only on Wikipedia-style passages.
**Prompt format:** Qwen3 chat template with thinking off; system message as in [src/task.py](src/task.py); user message `Passage: ...\n\nQuestion: ...`.
**Licence:** Apache 2.0, as the base model.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), an NVIDIA GPU (training used 2.3 GB of an 8 GB laptop GPU), and for the last steps [Ollama](https://ollama.com), a clone of [llama.cpp](https://github.com/ggml-org/llama.cpp) for its converter script, and a free [Gemini API key](https://aistudio.google.com/apikey) in `GEMINI_API_KEY` (read from the environment, never stored in a file). The base model (3.4 GB) downloads from Hugging Face on first use. Models are saved in `models/`, or in the folder named by `MODELS_DIR`; neither is in git.

```bash
uv sync                                     # install the exact package versions
uv run pytest                               # 7 quick tests of the prompt and the scores (no model needed)
uv run python get_data.py                   # 2,000 + 300 SQuAD v2 examples into data/ (not in git)
uv run python -m src.generate base          # the base model on the 300 test questions (about 1 minute)
uv run python -m src.train                  # QLoRA fine-tuning (about 7 minutes on an RTX 4060 laptop GPU)
uv run python -m src.generate finetuned     # the fine-tuned model on the same questions
uv run python -m src.judge                  # Gemini grades 30 answers of each model (about 5 minutes)
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
uv run python -m src.export                 # merge, convert to GGUF, create the Ollama model, check it
ollama run qwen3-1.7b-passage-qa --think=false
```

## Data and licences

- **SQuAD v2** (Rajpurkar, Jia and Liang, 2018): CC BY-SA 4.0. Passages are from Wikipedia.
- **Qwen3-1.7B** (Alibaba): Apache 2.0.
- **llama.cpp** (converter script, used from a separate clone): MIT.
- **Gemini 3.1 Flash-Lite** through the Gemini API free tier, under Google's API terms.

## Tools

Python, PyTorch, Hugging Face transformers, peft, trl and bitsandbytes, llama.cpp, Ollama, Google Gen AI SDK, Pydantic, pandas, matplotlib, pytest, ruff and uv.
