"""Turn the fine-tuned model into a GGUF file and run it in Ollama.

1. merge: add the LoRA matrices into the base weights (W + B·A), giving one normal model again
2. convert: llama.cpp's converter writes it as GGUF, the single-file format Ollama and llama.cpp run,
   quantized to 8 bits (q8_0): about half the size of bfloat16, with almost no loss
3. create: register it in Ollama with a Modelfile (the prompt template and settings)
4. check: answer 30 test questions through Ollama and compare with the Python model's answers

Needs llama.cpp's converter:  git clone --depth 1 https://github.com/ggml-org/llama.cpp  (set LLAMA_CPP to its folder)
Run it with:  uv run python -m src.export              (or only some steps: ... src.export create check)
Then chat with it:  ollama run qwen3-1.7b-passage-qa --think=false
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import ollama
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.generate import MODELS, RESULTS
from src.task import BASE_MODEL, SYSTEM, load, messages

OLLAMA_NAME = "qwen3-1.7b-passage-qa"
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP", Path.home() / "llama.cpp"))
GGUF = MODELS / f"{OLLAMA_NAME}-q8_0.gguf"

# Ollama builds the prompt with the chat template stored inside the GGUF file (Qwen3's own template),
# so the Modelfile only sets the default system message and the settings
MODELFILE = f'''FROM {GGUF}
SYSTEM """{SYSTEM}"""
PARAMETER temperature 0
PARAMETER num_ctx 2048
'''


def merge():
    """Base model (bfloat16) + adapter -> one merged model in models/merged."""
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, MODELS / "adapter").merge_and_unload()
    model.save_pretrained(MODELS / "merged")
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(MODELS / "merged")


def convert():
    """Write the GGUF file with llama.cpp's converter script."""
    script = LLAMA_CPP / "convert_hf_to_gguf.py"
    command = [
        sys.executable,
        str(script),
        str(MODELS / "merged"),
        "--outfile",
        str(GGUF),
        "--outtype",
        "q8_0",
    ]
    subprocess.run(command, check=True)


def create():
    """Register the GGUF file in Ollama under OLLAMA_NAME."""
    path = MODELS / "Modelfile"
    path.write_text(MODELFILE, encoding="utf-8")
    subprocess.run(["ollama", "create", OLLAMA_NAME, "-f", str(path)], check=True)


def check(n=30):
    """The first n test questions through Ollama, compared with the Python (transformers) answers."""
    examples = load("test")[:n]
    python_answers = pd.read_csv(RESULTS / "answers_finetuned.csv", keep_default_na=False)["prediction"][:n]
    ollama_answers = []
    for example in examples:
        # think=False: Qwen3 answers directly, as in training (else it first writes a "thinking" part)
        reply = ollama.chat(model=OLLAMA_NAME, messages=messages(example), think=False, keep_alive="5m")
        ollama_answers.append(reply["message"]["content"].strip())
    same = sum(a.lower() == b.lower() for a, b in zip(ollama_answers, python_answers, strict=True))
    result = {"questions": n, "same_answer_as_python": same, "gguf_gb": round(GGUF.stat().st_size / 1e9, 2)}
    (RESULTS / "ollama_check.json").write_text(json.dumps(result, indent=1))
    pd.DataFrame({"question": [e["question"] for e in examples], "python": python_answers,
                  "ollama": ollama_answers}).to_csv(RESULTS / "ollama_check.csv", index=False)  # fmt: skip
    print(result)


STEPS = {"merge": merge, "convert": convert, "create": create, "check": check}

if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:  # all four steps, or only the ones named
        STEPS[step]()
