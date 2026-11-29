"""Оценка zero-shot, few-shot и LoRA-адаптера для лабораторной 4.

Запуск: python lab04/run.py
Быстрый режим для CI: python lab04/run.py --fast
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from typing import Any
from pathlib import Path

import torch

#---------------------------------------------- PATHS AND CONSTANTS
HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER = ARTIFACTS / "adapter"
MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "mteb/GeoreviewClassification"
SEED = 0
SYSTEM_PROMPT = "Ты классифицируешь отзыв об организации. Определи оценку автора от 1 до 5. Отвечай только одной цифрой от 1 до 5."


def device_and_dtype():
    if torch.cuda.is_available(): return torch.device("cuda"), torch.float16
    if torch.backends.mps.is_available(): return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32

def model_load_kwargs():
    return {}


#---------------------------------------------- DATA SELECTION
def load_reviews(data_path=None):
    from datasets import load_dataset, load_from_disk
    return load_from_disk(data_path or os.environ["LAB_DATA"]) if data_path or os.environ.get("LAB_DATA") else load_dataset(DATASET_NAME)

def few_shot_examples(split):
    result, seen = [], set()
    for row in split:
        if row["label"] not in seen:
            result.append({"text": row["text"], "label": int(row["label"]) + 1}); seen.add(row["label"])
        if len(result) == 5: return result



#---------------------------------------------- PROMPT CONSTRUCTION
def messages_for(text, examples=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in examples or []:
        messages += [{"role": "user", "content": f"Отзыв:\n{example['text']}\n\nОценка?"}, {"role": "assistant", "content": str(example["label"])}]
    return messages + [{"role": "user", "content": f"Отзыв:\n{text}\n\nОценка?"}]

def chat_ids(tokenizer, messages, add_generation_prompt, max_len=2048):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

def parse_star(raw):
    match = re.search(r"(?<!\d)([1-5])(?!\d)", raw)
    return int(match.group(1)) if match else None

#---------------------------------------------- GENERATION AND PARSING
@torch.inference_mode()
def predict(model, tokenizer, rows, examples, device: torch.device) -> tuple[list[int | None], list[str], float, float]:
    """Жадная генерация не более трёх токенов и разбор только цифры 1–5."""
    predictions: list[int | None] = []
    raw_answers: list[str] = []
    prompt_tokens = 0
    started = time.perf_counter()
    model.eval()
    for row in rows:
        ids = chat_ids(tokenizer, messages_for(row["text"], examples), add_generation_prompt=True)
        prompt_tokens += len(ids)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        generated = model.generate(
            input_ids=input_ids, max_new_tokens=3, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )[0, len(ids):]
        raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
        raw_answers.append(raw)
        predictions.append(parse_star(raw))
    elapsed = time.perf_counter() - started
    return predictions, raw_answers, elapsed / len(rows), prompt_tokens / len(rows)




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="первые 24 тестовых отзыва")
    parser.add_argument("--data", help="папка dataset.save_to_disk либо переменная LAB_DATA")
    args = parser.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ARTIFACTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    device, dtype = device_and_dtype()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    dataset = load_reviews(args.data)
    limit = 24 if args.fast else 1000
    rows = dataset["test"].select(range(limit))
    labels = [int(row["label"]) + 1 for row in rows]
    few_examples = few_shot_examples(dataset["validation"])



if __name__ == "__main__":
    main()
