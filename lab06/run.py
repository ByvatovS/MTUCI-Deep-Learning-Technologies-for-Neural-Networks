"""Лабораторная 6. Задание: assignments/06/README.md в репозитории курса.

Запуск: python lab06/run.py, для CI python lab06/run.py --fast.
Полный прогон запускает llama-server на трех файлах весов из lab06/models/ и пишет журнал запросов.
Быстрый режим сервер не запускает: он пересчитывает показатели по журналу lab06/artifacts/requests.jsonl.
"""
import argparse
import gc
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
MODELS = HERE / "models"
CORPUS_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/corpus.json"
QUESTIONS_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/questions.json"
QWEN_MODEL = "Qwen/Qwen3-0.6B"
ENCODER_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5


# ---------------------------------------------- DATA AND CHUNKS
def read_json(path: Path) -> Any:
    """Читает JSON-файл в кодировке UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def download_data() -> Path:
    """Скачивает отсутствующие файлы данных курса в lab06/data."""
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in (("corpus.json", CORPUS_URL), ("questions.json", QUESTIONS_URL)):
        target = DATA / name
        if not target.exists():
            print(f"Скачиваю {name}...")
            with urllib.request.urlopen(url) as response:
                target.write_bytes(response.read())
    return DATA


def load_data(data_path: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Загружает данные из --data, LAB_DATA или скачанной папки по умолчанию."""
    given_path = data_path or os.environ.get("LAB_DATA")
    path = Path(given_path) if given_path else download_data()
    corpus_path, questions_path = path / "corpus.json", path / "questions.json"
    if not corpus_path.is_file() or not questions_path.is_file():
        raise FileNotFoundError(f"В папке {path} нужны corpus.json и questions.json")
    return read_json(corpus_path), read_json(questions_path)


def split_into_chunks(corpus: dict[str, Any]) -> list[dict[str, Any]]:
    """Разбивает корпус по тому же правилу, что и лабораторная 5."""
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
    """Выбирает устройство тем же способом, что в лабораторной 5."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Усредняет векторы токенов, исключая дополнения последовательностей."""
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


@torch.inference_mode()
def embed_texts(model: Any, tokenizer: Any, texts: list[str], device: torch.device, batch_size: int = 16) -> np.ndarray:
    """Строит нормированные векторы с параметрами лабораторной 5."""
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
    """Добавляет заголовок и префикс passage для E5."""
    heading = f"{chunk['heading']}\n" if chunk["heading"] else ""
    return f"passage: {heading}{chunk['text']}"


def squeeze(text: str) -> str:
    """Удаляет пробелы при проверке совпадения эталонного фрагмента."""
    return "".join(text.split())


def build_retrieval(chunks: list[dict[str, Any]], questions: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Ищет пять фрагментов для каждого вопроса, как в лабораторной 5."""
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


# ---------------------------------------------- PROMPT AND TOKENS
def context_text(chunks: list[dict[str, Any]], ids: list[int]) -> str:
    """Формирует пронумерованный контекст, как в лабораторной 5."""
    parts = []
    for number, chunk_id in enumerate(ids, 1):
        chunk = chunks[chunk_id]
        title = f"; заголовок: {chunk['heading']}" if chunk["heading"] else ""
        parts.append(f"[{number}] Документ: {chunk['doc']}{title}\n{chunk['text']}")
    return "\n\n".join(parts)


def messages_rag(question: str, context: str) -> list[dict[str, str]]:
    """Возвращает сообщения с исходной инструкцией помощника из лабораторной 5."""
    return [
        {"role": "system", "content": (
            "Ты отвечаешь только по данным фрагментам материалов курса. Ответь коротко и точно. "
            "Верни строго одну строку корректного JSON вида {\"answer\": \"...\", \"source\": номер}. "
            "source — номер фрагмента, который подтверждает ответ. Если ответа во фрагментах нет, верни "
            "{\"answer\": \"нет данных\", \"source\": null}."
        )},
        {"role": "user", "content": f"Фрагменты:\n{context}\n\nВопрос: {question}"},
    ]


def make_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Применяет шаблон чата Qwen с отключёнными размышлениями."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def count_tokens(tokenizer: Any, text: str) -> int:
    """Считает токены текста тем же токенизатором без добавления спецтокенов."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="режим CI: пересчет показателей по журналу")
    ap.add_argument("--data", help="папка с corpus.json и questions.json (или переменная LAB_DATA)")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    raise NotImplementedError("работа не начата")


if __name__ == "__main__":
    main()
