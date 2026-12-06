"""Сверка файлов моделей в рабочей копии с Git и манифестами SHA-256."""

import hashlib
import json
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "models"], cwd=root,
    ).decode("utf-8").split("\0")
    checked = 0
    for name in filter(None, paths):
        path = root / name
        data = path.read_bytes()
        committed = subprocess.check_output(
            ["git", "show", f"HEAD:{name}"], cwd=root,
        )
        if hashlib.sha256(data).digest() != hashlib.sha256(committed).digest():
            raise SystemExit(f"Рабочая копия отличается от Git: {name}")
        if path.suffix == ".json":
            metadata = json.loads(data)
            for artifact, expected in metadata.get("files", {}).items():
                actual = hashlib.sha256((path.parent / artifact).read_bytes())
                if actual.hexdigest() != expected:
                    member = f"{path.parent.name}/{artifact}"
                    raise SystemExit(f"Не совпал SHA-256: {member}")
        checked += 1
    if checked == 0:
        raise SystemExit("В клоне отсутствуют модели")
    print(f"С Git и манифестами сверено файлов: {checked}.")


if __name__ == "__main__":
    main()
