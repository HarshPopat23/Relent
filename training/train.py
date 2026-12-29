"""Train a small open model to choose the first and the last line of a clip.

Run it on a computer with an NVIDIA GPU, for example in Google Colab, and not on the PC of Relent:

    pip install unsloth
    python train.py --try        # 10 minutes: does everything work?
    python train.py              # the real training

It needs train.jsonl and val.jsonl of scripts/make_training.py in the same folder.
A 4B model needs about 10 GB of GPU memory, a 9B model about 22 GB (--model unsloth/Qwen3.5-9B).
It writes result.json with the score before and after, the trained part in "adapter", and the
model for Ollama as a .gguf file in "model". Nothing is uploaded.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

MAX_TOKENS = 4096
ANSWER_TOKENS = 40
LEARNING_RATE = 2e-4
# The model learns after so many questions.
STEP = 8
TRY_QUESTIONS, TRY_CHECKS = 40, 10
IGNORE = -100


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def text_tokenizer(tokenizer):
    """Qwen3.5 can also see pictures, and then its tokenizer is inside a processor."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def question(tokenizer, example: dict) -> str:
    """The text up to the answer, just as Ollama sends it when the model must not think first."""
    return tokenizer.apply_chat_template(
        example["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode(tokenizer, example: dict) -> dict | None:
    """Token numbers. Only the answer counts for learning. None when it is too long."""
    tokens = text_tokenizer(tokenizer)
    asked = tokens(question(tokenizer, example), add_special_tokens=False)["input_ids"]
    answer = tokens(example["messages"][-1]["content"], add_special_tokens=False)["input_ids"]
    answer = [*answer, tokens.eos_token_id]
    if len(asked) + len(answer) > MAX_TOKENS:
        return None
    return {"input_ids": asked + answer, "labels": [IGNORE] * len(asked) + answer}


def batch(examples: list[dict], pad: int) -> dict:
    import torch

    longest = max(len(example["input_ids"]) for example in examples)

    def fill(values: list[int], filler: int) -> list[int]:
        return values + [filler] * (longest - len(values))

    return {
        "input_ids": torch.tensor([fill(e["input_ids"], pad) for e in examples]),
        "labels": torch.tensor([fill(e["labels"], IGNORE) for e in examples]),
        "attention_mask": torch.tensor([fill([1] * len(e["input_ids"]), 0) for e in examples]),
    }


def numbers(text: str) -> tuple | None:
    try:
        data = json.loads(text[text.find("{") : text.rfind("}") + 1])
        return data["first"], data["last"]
    except (ValueError, KeyError, TypeError):
        return None


def check(model, tokenizer, examples: list[dict]) -> dict:
    """How often are the first and the last line exactly the ones that a person chose?"""
    import torch

    tokens, counts = text_tokenizer(tokenizer), {"start": 0, "end": 0, "both": 0, "no answer": 0}
    model.eval()
    for example in examples:
        asked = tokens(question(tokenizer, example), add_special_tokens=False, return_tensors="pt")
        asked = {name: value.to(model.device) for name, value in asked.items()}
        with torch.no_grad():
            made = model.generate(
                **asked,
                max_new_tokens=ANSWER_TOKENS,
                do_sample=False,
                eos_token_id=tokens.eos_token_id,
                pad_token_id=tokens.pad_token_id or tokens.eos_token_id,
            )
        said = tokens.decode(made[0][asked["input_ids"].shape[1] :], skip_special_tokens=True)
        found, right = numbers(said), numbers(example["messages"][-1]["content"])
        if not found:
            counts["no answer"] += 1
            continue
        start, end = found[0] == right[0], found[1] == right[1]
        counts["start"] += start
        counts["end"] += end
        counts["both"] += start and end
    return {**{name: count / max(1, len(examples)) for name, count in counts.items()}}


def load(name: str):
    """The model with a small part that can learn. Unsloth must be imported before transformers."""
    from unsloth import FastLanguageModel

    # Unsloth advises against 4 bits for training Qwen3.5.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name, max_seq_length=MAX_TOKENS, load_in_4bit=False, load_in_16bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_gradient_checkpointing="unsloth",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    return model, tokenizer


def learn(model, tokenizer, examples: list[dict], epochs: float, folder: Path) -> None:
    import torch
    from transformers import Trainer, TrainingArguments

    gpu = torch.cuda.is_available()
    modern = gpu and torch.cuda.is_bf16_supported()
    for value in model.parameters():
        if value.requires_grad and value.dtype == torch.float16:
            # An older GPU cannot learn with these short numbers.
            value.data = value.data.float()
    steps = max(1, math.ceil(len(examples) / STEP * epochs))
    tokens = text_tokenizer(tokenizer)
    pad = tokens.pad_token_id if tokens.pad_token_id is not None else tokens.eos_token_id
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(folder / "steps"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=STEP,
            max_steps=steps,
            learning_rate=LEARNING_RATE,
            warmup_steps=max(1, steps // 20),
            weight_decay=0.01,
            logging_steps=max(1, steps // 20),
            save_steps=max(25, steps // 4),
            save_total_limit=1,
            fp16=gpu and not modern,
            bf16=modern,
            report_to="none",
            remove_unused_columns=False,
            seed=3407,
        ),
        train_dataset=examples,
        data_collator=lambda items: batch(items, pad),
    )
    trainer.train()


def shown(name: str, score: dict) -> str:
    return f"{name:18}" + "  ".join(f"{key} {value:.0%}" for key, value in score.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("trained"))
    parser.add_argument("--model", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--try", dest="trial", action="store_true", help="a short test run")
    asked = parser.parse_args()
    began = time.time()
    train, val = read(asked.data / "train.jsonl"), read(asked.data / "val.jsonl")
    if not train or not val:
        raise SystemExit(
            "train.jsonl or val.jsonl is empty. You need clips from two videos or more."
        )
    if asked.trial:
        random.Random(1).shuffle(val)
        train, val, asked.epochs = train[:TRY_QUESTIONS], val[:TRY_CHECKS], 1
    asked.out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load(asked.model)
    ready = [made for example in train if (made := encode(tokenizer, example))]
    print(f"{len(ready)} questions to learn, {len(train) - len(ready)} are too long")
    before = check(model, tokenizer, val)
    print(shown("before", before), flush=True)
    learn(model, tokenizer, ready, asked.epochs, asked.out)
    after = check(model, tokenizer, val)
    print(shown("after", after), flush=True)
    result = {
        "model": asked.model,
        "trial": asked.trial,
        "learned": len(ready),
        "checked": len(val),
        "before": before,
        "after": after,
        "minutes": round((time.time() - began) / 60, 1),
    }
    # First the small and the sure things. Making the .gguf file can still fail.
    (asked.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    model.save_pretrained(str(asked.out / "adapter"))
    tokenizer.save_pretrained(str(asked.out / "adapter"))
    model.save_pretrained_gguf(str(asked.out / "model"), tokenizer, quantization_method="q4_k_m")
    files = [str(path) for path in asked.out.rglob("*.gguf") if "mmproj" not in path.name]
    print("The model for Ollama:", *files or ["not found, look for a .gguf file"], sep="\n  ")


if __name__ == "__main__":
    main()
