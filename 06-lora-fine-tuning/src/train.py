"""Fine-tune Qwen3-1.7B with QLoRA on 1,900 SQuAD v2 examples (100 more are held back to watch for overfitting).

QLoRA in two ideas:
- Q (quantized): the base model's weights are loaded in 4-bit, so the 1.7B model needs about 1.2 GB instead of 3.4 GB.
  They stay frozen: training never changes them.
- LoRA (low-rank adaptation): next to each big weight matrix W we train two thin matrices A and B,
  and the layer uses W + B·A. With rank 16 that is about 1% as many numbers as W. Only A and B are saved: the "adapter".

Run it with:  uv run python -m src.train      (about 15 minutes on an RTX 4060 laptop GPU)
Results: models/adapter (not in git), outputs/results/training_log.csv
"""

import json
import random
import time

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.generate import MODELS, RESULTS
from src.task import BASE_MODEL, load, prompt_text, target


def to_dataset(tokenizer, examples):
    """Prompt-completion pairs. The loss is computed only on the completion (the answer), not on the passage."""
    return Dataset.from_list(
        [{"prompt": prompt_text(tokenizer, e), "completion": target(e) + "<|im_end|>"} for e in examples]
    )


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    examples = load("train")
    random.seed(0)
    random.shuffle(examples)
    held_back, training = examples[:100], examples[100:]

    # the frozen base model in 4-bit NF4 ("normal float", made for weights that are bell-curve shaped)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,  # the maths runs in bfloat16
            bnb_4bit_use_double_quant=True,  # also compress the scaling numbers: saves a little more memory
        ),
        dtype=torch.bfloat16,
        device_map="cuda",
    )

    lora = LoraConfig(
        r=16,  # rank: how "thin" A and B are; 8-64 is usual
        lora_alpha=32,  # scaling of B·A; often 2 x r
        lora_dropout=0.05,
        target_modules="all-linear",  # adapters on every linear layer (attention and feed-forward)
        task_type="CAUSAL_LM",
    )

    config = SFTConfig(
        output_dir=str(MODELS / "checkpoints"),
        num_train_epochs=1,  # one pass over the 1,900 examples
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # 4 x 4 = 16 examples per weight update
        learning_rate=2e-4,  # LoRA tolerates a much higher rate than full fine-tuning
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # a number below 1 means a share of all steps: 5% warm-up
        max_length=768,  # passages are 150-450 tokens; longer ones are cut
        completion_only_loss=True,
        gradient_checkpointing=True,  # recompute instead of store: less memory, a bit slower
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=20,
        per_device_eval_batch_size=8,
        save_strategy="no",
        report_to="none",
        seed=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=to_dataset(tokenizer, training),
        eval_dataset=to_dataset(tokenizer, held_back),
        processing_class=tokenizer,
        peft_config=lora,
    )
    # PEFT's own count: 4-bit layers store two weights per number, so a plain count would be half too small
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")
    started = time.perf_counter()
    trainer.train()
    minutes = (time.perf_counter() - started) / 60

    trainer.model.save_pretrained(MODELS / "adapter")  # only the LoRA matrices: a few tens of MB
    tokenizer.save_pretrained(MODELS / "adapter")
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trainer.state.log_history).to_csv(RESULTS / "training_log.csv", index=False)
    stats = {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "training_minutes": round(minutes, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (RESULTS / "training_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
