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



if __name__ == "__main__":
    main()
