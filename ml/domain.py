"""Локальная слепая разметка снимков университетских страниц."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter

from app.audit import extract_evidence, now
from app.features import features, sufficient
from app.fetcher import Fetcher, FetchError
from app.models import ModelAdapter, current_dir
from app.purpose import obstruction
from ml.source import json_file


def collect(source, dest):
    if (dest / "labels.csv").exists():
        raise ValueError(
            "Разметка уже существует. Выберите новый каталог для нового снимка."
        )
    dest.mkdir(parents=True, exist_ok=True)
    fetcher, stop = Fetcher(), Event()

    def snapshot(row):
        start = perf_counter()
        entry = dict(
            row,
            checked=now(),
            final="",
            http=None,
            outcome="",
            sha256="",
            title="",
            error="",
        )
        try:
            r = fetcher.fetch(row["url"], stop)
            entry.update(final=r.url, http=r.status)
            if r.status != 200:
                entry["outcome"] = "HTTP " + str(r.status)
            else:
                page = extract_evidence(r)
                entry["title"] = page.title
                outcome, reason = obstruction(page, r.url)
                if outcome:
                    entry.update(outcome=outcome, error=reason)
                elif sufficient(features(page.text)):
                    sha = hashlib.sha256(page.text.encode()).hexdigest()
                    (dest / f"{sha}.txt").write_bytes(page.text.encode())
                    entry.update(outcome="Извлечено", sha256=sha)
                else:
                    entry["outcome"] = (
                        "Возможна динамическая страница"
                        if page.dynamic
                        else "Недостаточно текста"
                    )
        except FetchError as exc:
            entry.update(
                outcome=exc.outcome, final=exc.url, http=exc.status, error=str(exc)
            )
        return entry | {"seconds": round(perf_counter() - start, 3)}

    with (
        source.open(encoding="utf-8-sig", newline="") as f,
        ThreadPoolExecutor(4) as pool,
    ):
        results = list(pool.map(snapshot, csv.DictReader(f)))
    json_file(dest / "smoke.json", results)
    with (dest / "labels.csv").open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["url", "sha256", "score", "confirmed", "note"])
        for r in results:
            if r["sha256"]:
                writer.writerow([r["url"], r["sha256"], "", "", ""])
    print(
        json.dumps(
            [{k: r[k] for k in ("url", "outcome", "seconds")} for r in results],
            ensure_ascii=False,
            indent=2,
        )
    )


def evaluate(dest, package):
    from app.models import read_json
    from ml.train import summary

    snapshots = {
        r["url"]: r["sha256"] for r in read_json(dest / "smoke.json") if r["sha256"]
    }
    y, texts, seen = [], [], set()
    with (dest / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["confirmed"].strip().lower() != "да":
                continue
            sha = snapshots[row["url"]]
            if (
                sha != row["sha256"]
                or sha in seen
                or row["score"] not in list("012345")
            ):
                raise ValueError("Проверьте хеш, дубликаты и подтверждённую оценку")
            seen.add(sha)
            body = (dest / f"{sha}.txt").read_bytes()
            if hashlib.sha256(body).hexdigest() != sha:
                raise ValueError("Текст изменился после разметки")
            texts.append(body.decode())
            y.append(int(int(row["score"]) >= 3))
    if len(set(y)) != 2:
        raise ValueError("Для сравнения нужны подтверждённые примеры обоих классов")
    out = {}
    for name in ("model1", "model2"):
        adapter = ModelAdapter(package, name)
        out[name] = summary(y, adapter.probabilities(texts), adapter.meta["threshold"])
    json_file(
        dest / "metrics.json", dict(version=package.name, rows=len(y), models=out)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "evaluate"])
    parser.add_argument("--dest", type=Path, default=Path("data/domain"))
    parser.add_argument("--source", type=Path, default=Path("docs/domain_sample.csv"))
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.source, args.dest)
    else:
        evaluate(args.dest, current_dir())
