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
from collections import Counter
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



#---------------------------------------------- METRICS
def metrics_for(labels: list[int], predictions: list[int | None]) -> dict[str, object]:
    per_class: dict[str, float] = {}
    for cls in range(1, 6):
        tp = sum(label == cls and pred == cls for label, pred in zip(labels, predictions))
        fp = sum(label != cls and pred == cls for label, pred in zip(labels, predictions))
        fn = sum(label == cls and pred != cls for label, pred in zip(labels, predictions))
        per_class[str(cls)] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    valid = [(label, pred) for label, pred in zip(labels, predictions) if pred is not None]
    mae = sum(abs(label - pred) for label, pred in valid) / len(valid) if valid else None
    return {
        "accuracy": sum(label == pred for label, pred in zip(labels, predictions)) / len(labels),
        "f1_macro": sum(per_class.values()) / 5, "f1_per_class": per_class,
        "mae_stars": mae, "invalid": len(labels) - len(valid),
    }


def class_counts(labels: list[int]) -> dict[str, int]:
    counts = Counter(labels)
    return {str(cls): counts[cls] for cls in range(1, 6)}


def peak_memory_gb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 1024**3, 3)
    if device.type == "mps":
        return round(torch.mps.current_allocated_memory() / 1024**3, 3)
    return None



#---------------------------------------------- RESULT ASSEMBLY
def result_for(
    labels: list[int], predictions: list[int | None], sec_per_example: float,
    prompt_tokens: int, device: torch.device,
) -> dict[str, Any]:
    result = metrics_for(labels, predictions)
    result["sec_per_example"] = sec_per_example
    result["prompt_tokens"] = prompt_tokens
    result["peak_memory_gb"] = peak_memory_gb(device)
    return result


#---------------------------------------------- EVALUATION PIPELINE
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



    print(f"Загружаю {MODEL_NAME} на {device}; оценка {limit} отзывов")
    load_kwargs = model_load_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **load_kwargs)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype, **load_kwargs).to(device)
    zero, raw_zero, zero_seconds, zero_tokens = predict(base, tokenizer, rows, None, device)
    few, raw_few, few_seconds, few_tokens = predict(base, tokenizer, rows, few_examples, device)
    modes = {
        "zero_shot": result_for(labels, zero, zero_seconds, zero_tokens, device),
        "few_shot": result_for(labels, few, few_seconds, few_tokens, device),
    }
    adapter_predictions: list[int | None] = [None] * len(rows)
    raw_adapter: list[str] = [""] * len(rows)
    if ADAPTER.exists() and (ADAPTER / "adapter_config.json").exists():
        print("Подключаю LoRA-адаптер...")
        adapter_model = PeftModel.from_pretrained(base, ADAPTER).to(device)
        adapter_predictions, raw_adapter, seconds, tokens = predict(adapter_model, tokenizer, rows, None, device)
        modes["adapter"] = result_for(labels, adapter_predictions, seconds, tokens, device)
    else:
        print("Адаптер не найден: записаны zero-shot и few-shot. Сначала запустите train.ipynb.")

    fields = ["idx", "label", "zero_shot", "few_shot", "adapter", "raw_zero_shot", "raw_few_shot", "raw_adapter"]
    with (ARTIFACTS / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow({
                "idx": index, "label": label, "zero_shot": zero[index] or "", "few_shot": few[index] or "",
                "adapter": adapter_predictions[index] or "", "raw_zero_shot": raw_zero[index],
                "raw_few_shot": raw_few[index], "raw_adapter": raw_adapter[index],
            })
    metrics = {
        "model": MODEL_NAME, "dataset": DATASET_NAME, "n_test": len(rows), "fast": args.fast,
        "device": str(device), "class_counts": class_counts(labels), "few_shot_examples": few_examples,
        "modes": modes,
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, values in modes.items():
        print(f"{name}: accuracy={values['accuracy']:.3f}, macro-F1={values['f1_macro']:.3f}, MAE={values['mae_stars']}")



if __name__ == "__main__":
    main()
