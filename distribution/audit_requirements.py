"""Подсчёт логических операций и характеристик контрольного корпуса."""

import argparse
import ast
import io
import json
import re
import tokenize
from collections import Counter
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUSSIAN = re.compile("[А-Яа-яЁё]")
EXCLUDED = (
    ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
    ast.ClassDef, ast.Pass, ast.Global, ast.Nonlocal,
)


def code_table():
    groups = {"entrypoint": [ROOT / "main.py"]}
    for folder in ("app", "ml", "distribution", "tests"):
        groups[folder] = sorted((ROOT / folder).rglob("*.py"))
    result = {}
    for name, paths in groups.items():
        counts = Counter(files=len(paths))
        for path in paths:
            text = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(text, filename=str(path))
            counts["logical_statements"] += sum(
                isinstance(node, ast.stmt) and not isinstance(node, EXCLUDED)
                and not (isinstance(node, ast.Expr)
                         and isinstance(node.value, ast.Constant)
                         and isinstance(node.value.value, str))
                for node in ast.walk(tree)
            )
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            counts["russian_comments"] += sum(
                t.type == tokenize.COMMENT and bool(RUSSIAN.search(t.string))
                for t in tokens
            )
            counts["russian_docstrings"] += sum(
                bool(RUSSIAN.search(ast.get_docstring(node) or ""))
                for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef))
            )
        result[name] = dict(counts)
    return result


def corpus_table(path):
    rows = {
        name: json.loads((path / f"{name}.json").read_bytes())
        for name in ("train", "validation", "test")
    }
    report = {}
    for name, split in rows.items():
        columns = set.intersection(*(set(row) for row in split))
        report[name] = {
            "rows": len(split),
            "columns_present_in_every_row": sorted(columns),
            "labels": dict(Counter(row["label"] for row in split)),
            "languages": dict(Counter(row["language"] for row in split)),
            "domains": len({row["host"] for row in split}),
            "repeated_text_sha256": (
                len(split) - len({row["sha256"] for row in split})
            ),
            "repeated_final_url": (
                len(split) - len({row["final"] for row in split})
            ),
        }
    overlap = {}
    for a, b in combinations(rows, 2):
        overlap[f"{a}/{b}"] = {
            key: len(
                {row[key] for row in rows[a]} & {row[key] for row in rows[b]}
            )
            for key in ("host", "sha256", "final")
        }
    return {"splits": report, "overlap": overlap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    result = {"code": code_table()}
    if args.corpus:
        result["corpus"] = corpus_table(args.corpus)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
