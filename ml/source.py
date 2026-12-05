"""Детерминированная выборка диапазонов строк через публичный API Hugging Face."""

import argparse
import hashlib
import json
import random
import re
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "deepvk/cultura_ru_edu_llama3_annotations"
REV = "1082c2c8ac044d5fe1a9a27cb942e98ba7fa3110"
SEED = 42
SIZES = {"train": 10500, "validation": 1500, "test": 1500}
COLUMNS = ["text", "score", "explanation", "source"]


def repository(value):
    value = value.strip().removeprefix("https://huggingface.co/datasets/").rstrip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", value) or ".." in value:
        raise ValueError(
            "Укажите публичный идентификатор owner/dataset или URL Hugging Face"
        )
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def ranges(total, wanted, split, reserved_test=False):
    # Один случайный блок из каждого равного по размеру интервала исходного split.
    rng = random.Random(f"{SEED}/{split}")
    count = (wanted + 99) // 100
    if total < wanted:
        raise ValueError(f"{split}: недостаточно строк в источнике")
    for i in range(count):
        size = min(100, wanted - 100 * i)
        left, right = total * i // count, total * (i + 1) // count
        start = rng.randint(left, right - size)
        if reserved_test and split == "test":
            # Для контрольной версии используем свободное место внутри того же интервала.
            free = [
                j
                for j in range(left, right - size + 1)
                if j + size <= start or j >= start + size
            ]
            if not free:
                raise ValueError("Исходный test слишком мал для независимой проверки")
            start = random.Random(f"{SEED}/reserved/{i}").choice(free)
        yield start, size


def get_rows(session, repo, revision, split, start, size):
    params = dict(
        dataset=repo, config="default", split=split, offset=start, length=size
    )
    for attempt in range(5):
        r = session.get(
            "https://datasets-server.huggingface.co/rows",
            params=params,
            timeout=(12, 45),
        )
        if r.status_code != 429 or attempt == 4:
            break
        retry_after = r.headers.get("Retry-After", "")
        pause = int(retry_after) if retry_after.isdecimal() else 70 * (attempt + 1)
        print(f"Лимит источника. Следующий запрос через {pause} с", flush=True)
        time.sleep(pause)
    r.raise_for_status()
    if r.headers.get("x-revision") != revision:
        raise ValueError(
            "Ревизия ответа не совпала. Нужен кэш этой ревизии или SHA текущей."
        )
    rows = r.json()["rows"]
    if not rows or len(rows) > size:
        raise ValueError("Неожиданный размер ответа сервера датасетов")
    result = []
    for i, record in enumerate(rows, start):
        if record["row_idx"] != i or record.get("truncated_cells"):
            raise ValueError("Источник вернул неполную строку корпуса")
        result.append(
            {k: record["row"][k] for k in COLUMNS}
            | {"source_split": split, "source_row": i}
        )
    if len(result) < size:
        result.extend(
            get_rows(
                session, repo, revision, split, start + len(result), size - len(result)
            )
        )
    return result


def download(repo=REPO, revision=REV, root=Path("data"), reserved_test=False):
    repo = repository(repo)
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Для воспроизводимости требуется полный SHA ревизии")
    key_text = f"rows-v1/{repo}/{revision}/{SEED}/{SIZES}"
    block_key = hashlib.sha256(key_text.encode()).hexdigest()[:16]
    key = (
        hashlib.sha256(f"{key_text}/reserved-test".encode()).hexdigest()[:16]
        if reserved_test
        else block_key
    )
    base = root / "raw" / key
    base.parent.mkdir(parents=True, exist_ok=True)
    if base.exists():
        manifest = json.loads((base / "source.json").read_text("utf-8"))
        if all(digest(base / f"{s}.parquet") == manifest["hashes"][s] for s in SIZES):
            return base
        raise ValueError("Контрольная сумма кэша не совпала")
    with (
        requests.Session() as session,
        tempfile.TemporaryDirectory(dir=base.parent) as tmp,
    ):
        stage = Path(tmp) / key
        stage.mkdir()
        retry = Retry(
            total=2,
            backoff_factor=1,
            status_forcelist=(500, 502, 503, 504),
            respect_retry_after_header=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        r = session.get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{revision}",
            timeout=30,
        )
        r.raise_for_status()
        card = r.json()["cardData"]
        info = card["dataset_info"]
        totals = {s["name"]: s["num_examples"] for s in info["splits"]}
        manifest = dict(
            repo=repo,
            revision=revision,
            license=card.get("license"),
            seed=SEED,
            population=totals,
            hashes={},
            ranges={},
            sample=SIZES,
            reserved_test=reserved_test,
        )
        for split, target in SIZES.items():
            blocks = list(ranges(totals[split], target, split, reserved_test))
            manifest["ranges"][split] = blocks
            all_rows = []
            cache = root / "blocks" / block_key / split
            cache.mkdir(parents=True, exist_ok=True)
            for i, (start, n) in enumerate(blocks):
                if i % 10 == 0:
                    print(f"Загрузка {split} · блок {i + 1}/{len(blocks)}", flush=True)
                part = cache / f"{start}-{n}.parquet"
                if part.exists():
                    batch = pq.read_table(part).to_pylist()
                else:
                    batch = get_rows(session, repo, revision, split, start, n)
                    pending = stage / "part.tmp"
                    pq.write_table(pa.Table.from_pylist(batch), pending)
                    pending.replace(part)
                    time.sleep(2)
                all_rows.extend(batch)
            dest = stage / f"{split}.parquet"
            pq.write_table(pa.Table.from_pylist(all_rows), dest)
            manifest["hashes"][split] = digest(dest)
        json_file(stage / "source.json", manifest)
        try:
            stage.rename(base)
        except OSError:
            if not base.exists() or any(
                digest(base / f"{s}.parquet") != manifest["hashes"][s] for s in SIZES
            ):
                raise
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=REPO)
    parser.add_argument("--revision", default=REV)
    parser.add_argument("--baseline-test", action="store_true")
    args = parser.parse_args()
    print(download(args.dataset, args.revision, reserved_test=not args.baseline_test))
