"""Лабораторная 5: RAG по материалам курса с повторной проверкой ответа.

Запуск из корня репозитория: ``python lab05/run.py``.
Для короткой диагностической проверки: ``python lab05/run.py --fast``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ---------------------------------------------- PATHS AND CONSTANTS
HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
LOCAL_DATA = HERE / "data"
CORPUS_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/corpus.json"
QUESTIONS_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/questions.json"
QWEN_MODEL = "Qwen/Qwen3-0.6B"
ENCODER_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5
MAX_NEW_TOKENS = 64
REFUSAL = "нет данных"
JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)


# ---------------------------------------------- DATA LOADING AND CHUNKING
def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def download_data() -> Path:
    """Скачивает неизменяемый снимок задания только если локальных файлов ещё нет."""
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    for name, url in (("corpus.json", CORPUS_URL), ("questions.json", QUESTIONS_URL)):
        target = LOCAL_DATA / name
        if not target.exists():
            print(f"Скачиваю {name}...")
            with urllib.request.urlopen(url) as response:
                target.write_bytes(response.read())
    return LOCAL_DATA


def load_data(data_path: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    given_path = data_path or os.environ.get("LAB_DATA")
    path = Path(given_path) if given_path else download_data()
    corpus_path, questions_path = path / "corpus.json", path / "questions.json"
    if not corpus_path.exists() or not questions_path.exists():
        raise FileNotFoundError(f"В папке {path} нужны corpus.json и questions.json")
    return read_json(corpus_path), read_json(questions_path)


def split_into_chunks(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    """Реализует правило фрагментации из задания без разрезания исходных блоков."""
    chunks: list[dict[str, Any]] = []
    for document in corpus["documents"]:
        heading = ""
        pending: list[str] = []
        pending_words = 0

        def flush() -> None:
            nonlocal pending, pending_words
            if pending:
                chunks.append({
                    "id": len(chunks), "doc": document["doc"], "heading": heading,
                    "text": "\n\n".join(pending),
                })
            pending, pending_words = [], 0

        for raw_block in re.split(r"\n\s*\n", document["text"].strip()):
            block = raw_block.strip()
            if not block:
                continue
            if block.startswith("#"):
                flush()
                heading = block
                continue
            words = len(block.split())
            if words > 120:
                flush()
                chunks.append({"id": len(chunks), "doc": document["doc"], "heading": heading, "text": block})
            else:
                if pending and pending_words + words > 120:
                    flush()
                pending.append(block)
                pending_words += words
        flush()
    return chunks



# ---------------------------------------------- E5 RETRIEVAL
def device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


@torch.inference_mode()
def embed_texts(model: Any, tokenizer: Any, texts: list[str], device: torch.device, batch_size: int = 16) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size], return_tensors="pt", padding=True,
            truncation=True, max_length=512, add_special_tokens=False,
        )
        encoded = {name: value.to(device) for name, value in encoded.items()}
        hidden = model(**encoded).last_hidden_state
        vectors.append(masked_mean(hidden, encoded["attention_mask"]).float().cpu().numpy())
    matrix = np.concatenate(vectors, axis=0)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-12)


def chunk_for_encoder(chunk: dict[str, Any]) -> str:
    heading = f"{chunk['heading']}\n" if chunk["heading"] else ""
    return f"passage: {heading}{chunk['text']}"


def squeeze(text: str) -> str:
    return "".join(text.split())


def build_retrieval(chunks: list[dict[str, Any]], questions: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from transformers import AutoModel, AutoTokenizer

    print(f"Загружаю энкодер {ENCODER_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_MODEL)
    model = AutoModel.from_pretrained(ENCODER_MODEL).to(device).eval()
    chunk_vectors = embed_texts(model, tokenizer, [chunk_for_encoder(chunk) for chunk in chunks], device)
    question_vectors = embed_texts(model, tokenizer, [f"query: {question['question']}" for question in questions], device)

    rows: list[dict[str, Any]] = []
    for question, vector in zip(questions, question_vectors):
        scores = vector @ chunk_vectors.T
        top = np.argsort(-scores, kind="stable")[:TOP_K].astype(int).tolist()
        if question["answerable"]:
            evidence = squeeze(question["evidence"])
            hit: bool | None = any(evidence in squeeze(chunks[index]["text"]) for index in top)
        else:
            hit = None
        rows.append({
            "id": question["id"], "top": top,
            "scores": [round(float(scores[index]), 6) for index in top], "hit": hit,
        })

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    hits = [row["hit"] for row in rows if row["hit"] is not None]
    return {"encoder": ENCODER_MODEL, "k": TOP_K, "questions": rows, "hit_rate": sum(hits) / len(hits)}



# ---------------------------------------------- PROMPTS AND MODEL OUTPUT
def messages_no_search(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": (
            "Кратко ответь на вопрос о материалах курса. Верни строго одну строку корректного JSON "
            "вида {\"answer\": \"...\", \"source\": null}. Если достоверного ответа нет, напиши "
            "{\"answer\": \"нет данных\", \"source\": null}."
        )},
        {"role": "user", "content": f"Вопрос: {question}"},
    ]


def context_text(chunks: list[dict[str, Any]], ids: list[int]) -> str:
    parts = []
    for number, chunk_id in enumerate(ids, 1):
        chunk = chunks[chunk_id]
        title = f"; заголовок: {chunk['heading']}" if chunk["heading"] else ""
        parts.append(f"[{number}] Документ: {chunk['doc']}{title}\n{chunk['text']}")
    return "\n\n".join(parts)


def messages_rag(question: str, context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": (
            "Ты отвечаешь только по данным фрагментам материалов курса. Ответь коротко и точно. "
            "Верни строго одну строку корректного JSON вида {\"answer\": \"...\", \"source\": номер}. "
            "source — номер фрагмента, который подтверждает ответ. Если ответа во фрагментах нет, верни "
            "{\"answer\": \"нет данных\", \"source\": null}."
        )},
        {"role": "user", "content": f"Фрагменты:\n{context}\n\nВопрос: {question}"},
    ]


def normalize(text: str) -> str:
    return "".join(symbol for symbol in text.lower().replace("ё", "е") if symbol.isalnum())


def is_refusal(answer: str) -> bool:
    return normalize(REFUSAL) in normalize(answer)


def same_answer(first: str, second: str) -> bool:
    first_normalized, second_normalized = normalize(first), normalize(second)
    return bool(first_normalized and second_normalized and (
        first_normalized in second_normalized or second_normalized in first_normalized
    ))


def parse_json_answer(raw: str) -> tuple[str, int | None]:
    """Возвращает answer и допустимый source; пустой answer означает invalid."""
    match = JSON_PATTERN.search(raw)
    if match is None:
        return "", None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return "", None
    answer = parsed.get("answer")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return "", None
    source = parsed.get("source")
    source = source if isinstance(source, int) and not isinstance(source, bool) else None
    return str(answer).strip(), source


def chat_input_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def generate_json(model: Any, tokenizer: Any, messages: list[dict[str, str]], device: torch.device) -> tuple[str, int, float]:
    ids = chat_input_ids(tokenizer, messages)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    started = time.perf_counter()
    generated = model.generate(
        input_ids=input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
    )[0, len(ids):]
    seconds = time.perf_counter() - started
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), len(ids), seconds




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="взять первые 10 вопросов")
    parser.add_argument("--data", help="папка с corpus.json и questions.json; иначе используется LAB_DATA")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    corpus, all_questions = load_data(args.data)
    questions = all_questions[:10] if args.fast else all_questions
    chunks = split_into_chunks(corpus)
    (ARTIFACTS / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Фрагментов: {len(chunks)}; вопросов: {len(questions)}")


    device, _ = device_and_dtype()
    retrieval = build_retrieval(chunks, questions, device)
    (ARTIFACTS / "retrieval.json").write_text(json.dumps(retrieval, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
