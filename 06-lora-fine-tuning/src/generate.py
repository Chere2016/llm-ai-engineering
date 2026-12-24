"""Answer the 300 test questions with the base model or the fine-tuned one, and save the answers.

  uv run python -m src.generate base        Qwen3-1.7B as downloaded
  uv run python -m src.generate finetuned   Qwen3-1.7B + our LoRA adapter (models/adapter)

Results: outputs/results/answers_<name>.csv and scores_<name>.json
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.task import BASE_MODEL, LAB, load, prompt_text, summary

MODELS = Path(os.environ.get("MODELS_DIR", LAB / "models"))  # big files: kept out of git
RESULTS = LAB / "outputs" / "results"


def load_model(name):
    """The base model in bfloat16 on the GPU; for "finetuned", with the LoRA adapter on top."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"  # for batches: pad on the left so every answer starts at the same place
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    if name == "finetuned":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, MODELS / "adapter")
    model.eval()
    return model, tokenizer


@torch.no_grad()
def answer_all(model, tokenizer, examples, batch_size=8, max_new_tokens=48):
    """Greedy answers (always the most likely next token), in batches. Returns the answers as text."""
    answers = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        inputs = tokenizer([prompt_text(tokenizer, e) for e in batch], return_tensors="pt", padding=True).to(
            "cuda"
        )
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = output[:, inputs["input_ids"].shape[1] :]  # only what the model wrote
        answers += [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
    return answers


def main(name):
    examples = load("test")
    model, tokenizer = load_model(name)
    started = time.perf_counter()
    answers = answer_all(model, tokenizer, examples)
    seconds = time.perf_counter() - started
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = {"id": [e["id"] for e in examples], "question": [e["question"] for e in examples],
             "truth": [e["answer"] or "" for e in examples], "prediction": answers}  # fmt: skip
    pd.DataFrame(table).to_csv(RESULTS / f"answers_{name}.csv", index=False)
    scores = summary(examples, answers) | {"seconds_per_answer": round(seconds / len(examples), 3)}
    (RESULTS / f"scores_{name}.json").write_text(json.dumps(scores, indent=1))
    print(name, json.dumps(scores))


if __name__ == "__main__":
    main(sys.argv[1])
