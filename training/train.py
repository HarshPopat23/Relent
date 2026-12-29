"""Train a small open model to choose the first and the last line of a clip.

Run it on a computer with an NVIDIA GPU, for example in Google Colab, and not on the PC of Relent:

    pip install unsloth
    python train.py --try        # 10 minutes: does everything work?
    python train.py              # the real training

--keep FOLDER saves the progress in that folder, for example on Google Drive. When Colab stops, start
the same command again: it goes on from the last save. The finished model is copied there too.

It needs train.jsonl and val.jsonl of scripts/make_training.py in the same folder.
A 4B model needs about 10 GB of GPU memory, a 9B model about 22 GB (--model unsloth/Qwen3.5-9B).
It writes result.json with the score before and after, the trained part in "adapter", and the
model for Ollama as a .gguf file in "model". Nothing is uploaded.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

MAX_TOKENS = 4096
ANSWER_TOKENS = 40
LEARNING_RATE = 2e-4
# The model learns after so many questions.
STEP = 8
TRY_QUESTIONS, TRY_CHECKS = 40, 10
# The progress is saved after so many steps, about 10 minutes on a free GPU. A long training saves
# less often: each save is about 0.4 GB, and Google Drive keeps the deleted ones in its trash.
SAVE_STEPS = 20
MOST_SAVES = 8
MODEL_FILE = "relent-clip.gguf"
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


def last_save(folder: Path) -> str | None:
    """The newest progress that is complete. Colab can stop in the middle of a save."""
    found = sorted(folder.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    needed = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
    for path in reversed(found):
        try:
            json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        weights = [*path.glob("adapter_model.*")]
        parts = [path / name for name in needed] + weights
        if weights and all(part.is_file() and part.stat().st_size for part in parts):
            return str(path)
    return None


def same_training(folder: Path, asked: argparse.Namespace) -> None:
    """Stop when this folder has the progress of other examples, so that nothing gets mixed."""
    data = hashlib.sha256()
    for name in ("train.jsonl", "val.jsonl"):
        data.update((asked.data / name).read_bytes())
    mine = {
        "examples": data.hexdigest(),
        "model": asked.model,
        "epochs": asked.epochs,
        "trial": asked.trial,
    }
    saved = folder / "training.json"
    if saved.is_file() and json.loads(saved.read_text(encoding="utf-8")) != mine:
        raise SystemExit(
            f"{folder} has the progress of another training. Give --keep a new folder name."
        )
    saved.write_text(json.dumps(mine, indent=1), encoding="utf-8")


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
            save_steps=max(SAVE_STEPS, math.ceil(steps / MOST_SAVES)),
            # Two, because the newest one can be broken after a stop.
            save_total_limit=2,
            fp16=gpu and not modern,
            bf16=modern,
            report_to="none",
            remove_unused_columns=False,
            seed=3407,
        ),
        train_dataset=examples,
        data_collator=lambda items: batch(items, pad),
    )
    saved = last_save(folder / "steps")
    if saved:
        print(f"Goes on from {Path(saved).name} of {steps} steps", flush=True)
    trainer.train(resume_from_checkpoint=saved)


def shown(name: str, score: dict) -> str:
    return f"{name:18}" + "  ".join(f"{key} {value:.0%}" for key, value in score.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("trained"))
    parser.add_argument("--keep", type=Path, help="a folder for the progress and the model")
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
    keep = asked.keep or asked.out
    keep.mkdir(parents=True, exist_ok=True)
    if asked.keep:
        same_training(keep, asked)
        if (keep / MODEL_FILE).is_file():
            print(f"This training is finished: {keep / MODEL_FILE}")
            return

    model, tokenizer = load(asked.model)
    ready = [made for example in train if (made := encode(tokenizer, example))]
    print(f"{len(ready)} questions to learn, {len(train) - len(ready)} are too long")
    first = keep / "before.json"
    if asked.keep and first.is_file():
        before = json.loads(first.read_text(encoding="utf-8"))
    else:
        before = check(model, tokenizer, val)
        first.write_text(json.dumps(before), encoding="utf-8")
    print(shown("before", before), flush=True)
    learn(model, tokenizer, ready, asked.epochs, keep)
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
    (keep / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    model.save_pretrained(str(asked.out / "adapter"))
    tokenizer.save_pretrained(str(asked.out / "adapter"))
    model.save_pretrained_gguf(str(asked.out / "model"), tokenizer, quantization_method="q4_k_m")
    files = [str(path) for path in asked.out.rglob("*.gguf") if "mmproj" not in path.name]
    if not files:
        raise SystemExit("The .gguf file was not made. Send the text above. The progress is saved.")
    if asked.keep:
        # With another name first, so that half a file never looks finished.
        half = keep / f"{MODEL_FILE}.part"
        shutil.copyfile(files[0], half)
        half.replace(keep / MODEL_FILE)
        files = [str(keep / MODEL_FILE)]
    print("The model for Ollama:", *files, sep="\n  ")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
