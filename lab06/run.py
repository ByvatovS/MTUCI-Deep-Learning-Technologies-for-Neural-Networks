"""Лабораторная 6. Задание: assignments/06/README.md в репозитории курса.

Запуск: python lab06/run.py, для CI python lab06/run.py --fast.
Полный прогон запускает llama-server на трех файлах весов из lab06/models/ и пишет журнал запросов.
Быстрый режим сервер не запускает: он пересчитывает показатели по журналу lab06/artifacts/requests.jsonl.
"""
import argparse
import gc
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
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
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8090
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
VARIANTS = {
    "bf16": "qwen3-0.6b-bf16.gguf",
    "q8_0": "qwen3-0.6b-q8_0.gguf",
    "q4_k_m": "qwen3-0.6b-q4_k_m.gguf",
}
JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)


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


# ---------------------------------------------- LLAMA SERVER
def resolve_server(server: str | None = None) -> str:
    """Находит исполняемый файл из --server, LAB_SERVER или PATH."""
    requested = server or os.environ.get("LAB_SERVER") or "llama-server"
    executable = shutil.which(requested)
    if executable is None:
        raise FileNotFoundError(
            f"Не найден llama-server: {requested}. Установите llama.cpp или укажите путь через --server / LAB_SERVER."
        )
    return str(Path(executable).resolve())


def wait_for_server(process: subprocess.Popen, timeout: float = 180.0) -> None:
    """Ждёт ответа /health с кодом 200 или сообщает об ошибке запуска."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server завершился при запуске с кодом {process.returncode}")
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2) as response:
                if response.status == 200 and process.poll() is None:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise TimeoutError(f"llama-server не ответил на /health за {timeout:g} секунд")


@contextmanager
def running_server(model_path: Path, server: str | None = None):
    """Запускает сервер для GGUF и гарантированно останавливает его после работы."""
    executable = resolve_server(server)
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Файл весов GGUF не найден: {model_path}")

    # Не отправляем запросы в уже запущенный чужой сервер на этом порту.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        if probe.connect_ex((SERVER_HOST, SERVER_PORT)) == 0:
            raise RuntimeError(f"Порт {SERVER_PORT} уже занят. Освободите его перед запуском лабораторной.")

    command = [
        executable, "--model", str(model_path), "--host", SERVER_HOST,
        "--port", str(SERVER_PORT), "--ctx-size", "4096", "--parallel", "1", "--cache-ram", "0",
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server(process)
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def request_completion(prompt: str, timeout: float = 180.0) -> tuple[str, float, float]:
    """Читает SSE-ответ и возвращает текст, время первого токена и полное время."""
    payload = {
        "prompt": prompt, "n_predict": 64, "temperature": 0,
        "stream": True, "cache_prompt": False,
    }
    request = urllib.request.Request(
        f"{SERVER_URL}/completion", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST",
    )
    pieces: list[str] = []
    first_token_time: float | None = None
    finished = False
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for line in response:
                line = line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"Ошибка llama-server: {event['error']}")
                content = event.get("content", "")
                if not isinstance(content, str):
                    raise ValueError("llama-server вернул некорректное поле content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter() - started
                    pieces.append(content)
                if event.get("stop") is True:
                    finished = True
                    break
            total_time = time.perf_counter() - started
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Не удалось получить ответ от llama-server: {exc}") from exc
    if not finished:
        raise RuntimeError("Поток llama-server прервался до завершающего события")
    if first_token_time is None:
        raise RuntimeError("llama-server завершил поток без текстового ответа")
    return "".join(pieces), first_token_time, total_time


# ---------------------------------------------- EXPERIMENT AND JOURNAL
def parse_json_answer(raw: str) -> tuple[str | None, int | None]:
    """Извлекает первый JSON-ответ в формате, который проверяют тесты."""
    match = JSON_PATTERN.search(raw)
    if match is None:
        return None, None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    answer, source = parsed.get("answer"), parsed.get("source")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool) or not str(answer).strip():
        return None, None
    if not isinstance(source, int) or isinstance(source, bool):
        source = None
    return str(answer).strip(), source


@contextmanager
def monitor_rss(process: subprocess.Popen):
    """Измеряет пиковую RSS процесса сервера во время обработки запросов."""
    server_process = psutil.Process(process.pid)
    stopped = threading.Event()
    peak = [server_process.memory_info().rss]

    def sample() -> None:
        while not stopped.wait(0.05):
            try:
                peak[0] = max(peak[0], server_process.memory_info().rss)
            except psutil.NoSuchProcess:
                return

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        stopped.set()
        thread.join()
        try:
            peak[0] = max(peak[0], server_process.memory_info().rss)
        except psutil.NoSuchProcess:
            pass


def server_version(executable: str) -> str:
    """Получает строку версии запущенного исполняемого файла llama-server."""
    result = subprocess.run(
        [executable, "--version"], capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=30, check=True,
    )
    version = (result.stdout or result.stderr).strip()
    if not version:
        raise RuntimeError("llama-server --version не вернул строку версии")
    return version


def make_request_row(
    variant: str, question: dict[str, Any], search: dict[str, Any],
    chunks: list[dict[str, Any]], tokenizer: Any, warmup: bool,
) -> dict[str, Any]:
    """Готовит один запрос и возвращает запись журнала без эталонного ответа."""
    context = context_text(chunks, search["top"])
    prompt = make_prompt(tokenizer, messages_rag(question["question"], context))
    prompt_tokens = count_tokens(tokenizer, prompt)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    raw, ttft, total = request_completion(prompt)
    answer, source = parse_json_answer(raw)
    return {
        "variant": variant, "id": question["id"], "warmup": warmup, "started": started,
        "top": search["top"], "scores": search["scores"],
        "prompt_tokens": prompt_tokens, "output_tokens": count_tokens(tokenizer, raw),
        "ttft_sec": ttft, "total_sec": total, "raw": raw, "answer": answer, "source": source,
    }


def write_json_atomic(path: Path, payload: str) -> None:
    """Записывает результат через временный файл, не обрывая существующий файл при ошибке."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_experiment(data_path: str | None, server: str | None) -> None:
    """Выполняет три прогона и сохраняет журнал и метаданные измерений."""
    from transformers import AutoTokenizer

    executable = resolve_server(server)
    model_paths = {name: MODELS / filename for name, filename in VARIANTS.items()}
    for path in model_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Файл весов GGUF не найден: {path}")
    version = server_version(executable)
    corpus, questions = load_data(data_path)
    if not questions:
        raise ValueError("Список вопросов пуст")
    chunks = split_into_chunks(corpus)
    retrieval = build_retrieval(chunks, questions, device_and_dtype()[0])
    by_id = {row["id"]: row for row in retrieval["questions"]}
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    rows: list[dict[str, Any]] = []
    variant_metadata: dict[str, dict[str, Any]] = {}

    for variant, model_path in model_paths.items():
        print(f"Вариант {variant}: запускаю сервер...", flush=True)
        with running_server(model_path, executable) as process:
            with monitor_rss(process) as peak:
                warmup = questions[0]
                rows.append(make_request_row(variant, warmup, by_id[warmup["id"]], chunks, tokenizer, True))
                for index, question in enumerate(questions, 1):
                    rows.append(make_request_row(variant, question, by_id[question["id"]], chunks, tokenizer, False))
                    print(f"{variant}: {index}/{len(questions)}", flush=True)
            variant_metadata[variant] = {
                "file": model_path.name, "file_bytes": model_path.stat().st_size, "rss_bytes": peak[0],
            }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": QWEN_MODEL, "encoder": ENCODER_MODEL, "server": version, "k": TOP_K,
        "ctx_size": 4096, "n_questions": len(questions), "variants": variant_metadata,
    }
    write_json_atomic(ARTIFACTS / "run_metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    journal = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_json_atomic(ARTIFACTS / "requests.jsonl", journal)
    print(f"Журнал сохранён: {ARTIFACTS / 'requests.jsonl'}")


# ---------------------------------------------- METRICS
def normalize(text: str) -> str:
    """Нормализует текст для сопоставления с эталонными ответами."""
    return "".join(symbol for symbol in text.lower().replace("ё", "е") if symbol.isalnum())


def is_refusal(answer: str | None) -> bool:
    """Определяет ответ «нет данных» с учётом регистра и пунктуации."""
    return answer is not None and normalize("нет данных") in normalize(answer)


def outcome(question: dict[str, Any], answer: str | None) -> str:
    """Классифицирует ответ по эталону вопроса."""
    if is_refusal(answer):
        return "refusal_wrong" if question["answerable"] else "refusal_correct"
    if answer is not None and question["answerable"]:
        if any(normalize(reference) in normalize(answer) for reference in question["answers"]):
            return "correct"
    return "fabricated"


def read_journal(path: Path) -> list[dict[str, Any]]:
    """Читает сохранённые строки журнала и указывает номер ошибочной строки."""
    if not path.is_file():
        raise FileNotFoundError(f"Нет журнала {path}. Сначала выполните полный прогон.")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Некорректный JSON в {path}, строка {line_number}") from exc
    if not rows:
        raise ValueError(f"Журнал пуст: {path}")
    return rows


def calculate_metrics(
    rows: list[dict[str, Any]], questions: list[dict[str, Any]], metadata: dict[str, Any],
) -> dict[str, Any]:
    """Вычисляет показатели без прогрева и объединяет их с данными о сервере."""
    by_id = {question["id"]: question for question in questions}
    if not by_id or len(by_id) != len(questions):
        raise ValueError("Список вопросов пуст или содержит повторяющиеся id")
    if metadata.get("n_questions") != len(questions):
        raise ValueError("Число вопросов в метаданных не совпадает с текущим набором")
    if any(row.get("variant") not in VARIANTS for row in rows):
        raise ValueError("В журнале найден неизвестный вариант весов")

    result = {
        key: metadata[key] for key in ("model", "encoder", "server", "k", "ctx_size", "n_questions")
    }
    result["variants"] = {}
    for variant in VARIANTS:
        variant_rows = [row for row in rows if row["variant"] == variant]
        working = [row for row in variant_rows if row["warmup"] is False]
        if not any(row["warmup"] is True for row in variant_rows):
            raise ValueError(f"В журнале нет прогревочного запроса для {variant}")
        ids = [row["id"] for row in working]
        if len(ids) != len(by_id) or set(ids) != set(by_id):
            raise ValueError(f"Для {variant} нужны все вопросы по одному разу")
        for row in working:
            if not (0 < row["ttft_sec"] <= row["total_sec"]):
                raise ValueError(f"Некорректные времена для {variant}, вопрос {row['id']}")
            if row["prompt_tokens"] <= 0 or row["output_tokens"] <= 0:
                raise ValueError(f"Некорректное число токенов для {variant}, вопрос {row['id']}")

        n = len(working)
        total_times = sorted(row["total_sec"] for row in working)
        generation_time = sum(row["total_sec"] - row["ttft_sec"] for row in working)
        if generation_time <= 0:
            raise ValueError(f"Для {variant} сумма времени генерации должна быть больше нуля")
        answerable = sum(bool(by_id[row["id"]]["answerable"]) for row in working)
        unanswerable = n - answerable
        if not answerable or not unanswerable:
            raise ValueError("Для долей качества нужны вопросы с ответом и без ответа")
        outcomes = [outcome(by_id[row["id"]], row["answer"]) for row in working]
        output_tokens = sum(row["output_tokens"] for row in working)
        saved = metadata["variants"][variant]
        values = {key: saved[key] for key in ("file", "file_bytes", "rss_bytes")}
        values.update({
            "n_requests": n,
            "ttft_mean": sum(row["ttft_sec"] for row in working) / n,
            "total_mean": sum(total_times) / n,
            "total_p95": total_times[math.ceil(0.95 * n) - 1],
            "tokens_per_second": output_tokens / generation_time,
            "prompt_tokens_mean": sum(row["prompt_tokens"] for row in working) / n,
            "output_tokens_total": output_tokens,
            "refusal_rate": sum(is_refusal(row["answer"]) for row in working) / n,
            "correct": outcomes.count("correct") / answerable,
            "fabricated": outcomes.count("fabricated") / n,
            "refusal_correct": outcomes.count("refusal_correct") / unanswerable,
            "refusal_wrong": outcomes.count("refusal_wrong") / answerable,
            "invalid": sum(row["answer"] is None for row in working),
        })
        result["variants"][variant] = values
    return result


def recalculate_metrics(data_path: str | None = None) -> None:
    """Пересчитывает metrics.json по журналу и сохранённым метаданным."""
    rows = read_journal(ARTIFACTS / "requests.jsonl")
    metadata_path = ARTIFACTS / "run_metadata.json"
    # metrics.json также хранит размеры и RSS, поэтому достаточно двух сдаваемых артефактов.
    if not metadata_path.is_file():
        metadata_path = ARTIFACTS / "metrics.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("Нет run_metadata.json или metrics.json с метаданными полного прогона")
    metadata = read_json(metadata_path)
    _, questions = load_data(data_path)
    metrics = calculate_metrics(rows, questions, metadata)
    write_json_atomic(ARTIFACTS / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(f"Метрики сохранены: {ARTIFACTS / 'metrics.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="режим CI: пересчет показателей по журналу")
    ap.add_argument("--data", help="папка с corpus.json и questions.json (или переменная LAB_DATA)")
    ap.add_argument("--server", help="путь к llama-server (или переменная LAB_SERVER)")
    args = ap.parse_args()
    if args.fast:
        recalculate_metrics(args.data)
    else:
        run_experiment(args.data, args.server)
        recalculate_metrics(args.data)


if __name__ == "__main__":
    main()
