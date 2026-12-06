"""Сборка переносимого EduAudit для Windows x64 в отдельном каталоге."""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "linear-svc": ("manifest.json", "svc.json", "svc.npz"),
    "39b4a320674c4d86a09c785ac0293e9e": (
        "manifest.json", "metrics.json", "model1.json", "model1.npz", "model2.json", "model2.npz", "model2.cbm",
    ),
    "ee02921c391246969b07bfe03423987c": (
        "manifest.json", "metrics.json", "model1.json", "model1.npz", "model2.json", "model2.npz", "model2.cbm",
    ),
}
BUILD_TOOLS = ("PyInstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes", "setuptools")
TRAINING_METADATA = ("scikit-learn", "scipy", "numpy", "threadpoolctl")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def notices(root):
    packages = [line.partition("==")[0] for line in (ROOT / "requirements.txt").read_text().splitlines()]
    lines = []
    for package in sorted(set(packages) | set(BUILD_TOOLS), key=str.casefold):
        item = distribution(package)
        index = root / package
        lines.append(f"{package} {item.version}")
        for path in item.files or ():
            if not any(part.endswith(".dist-info") or part == "licenses" for part in path.parts):
                continue
            if "licenses" not in path.parts and not path.name.lower().startswith(("license", "copying", "notice")):
                continue
            source = Path(item.locate_file(path))
            if source.is_file():
                index.mkdir(parents=True, exist_ok=True)
                filename = "-".join(path.parts[path.parts.index("licenses") + 1:]) if "licenses" in path.parts else path.name
                shutil.copyfile(source, index / filename)
    root.mkdir(exist_ok=True)
    for name in ("LICENSE.txt", "LICENSE"):
        source = Path(sys.base_prefix) / name
        if source.is_file():
            shutil.copyfile(source, root / "CPython-LICENSE.txt")
            break
    (root / "VERSIONS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(ROOT / "distribution/dependencies.md", root / "DEPENDENCIES.md")


def archive(root, output):
    manifest = "".join(
        f"{sha(path)}  {path.relative_to(root).as_posix()}\n"
        for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS.txt"
    )
    (root / "SHA256SUMS.txt").write_text(manifest, encoding="utf-8", newline="\n")
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                bundle.write(path, Path(root.name) / path.relative_to(root))
    with ZipFile(output) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Повреждён ZIP дистрибутива")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "local" / "release-build")
    args = parser.parse_args()
    if sys.platform != "win32" or struct.calcsize("P") != 8 or sys.version_info[:2] != (3, 12):
        parser.error("Для сборки требуется Windows и Python 3.12 x64")
    work = args.work.resolve()
    if not work.is_relative_to(ROOT / "local"):
        parser.error("Каталог сборки должен находиться в local/ проекта")
    work.mkdir(parents=True, exist_ok=True)
    if (work / "dist/EduAudit").exists():
        parser.error("Выберите новый каталог для повторной сборки")
    assets = work / "assets"
    for version, names in MODEL_FILES.items():
        target = assets / "models" / version
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(ROOT / "models" / version / name, target / name)
    (assets / "reports").mkdir(exist_ok=True)
    for name in (
        "metrics.json", "svc_control_reproduction.json",
        "domain_classifier_holdout.json",
    ):
        shutil.copyfile(ROOT / "reports" / name, assets / "reports" / name)
    command = [sys.executable, "-m", "PyInstaller", "--onedir", "--console", "--noconfirm",
               "--noupx", "--name", "EduAudit", "--paths", str(ROOT), "--distpath", str(work / "dist"),
               "--workpath", str(work / "work"), "--specpath", str(work),
               "--exclude-module", "tkinter", "--exclude-module", "pytest",
               "--python-option", "X utf8"]
    for folder in ("models", "reports"):
        command.extend(("--add-data", f"{assets / folder};{folder}"))
    # Воспроизводимость требует версий библиотек из метаданных пакетов.
    for package in TRAINING_METADATA:
        command.extend(("--copy-metadata", package))
    command.extend(("--hidden-import", "sklearn.svm._liblinear", str(ROOT / "main.py")))
    subprocess.run(command, cwd=ROOT, check=True)
    target = work / "dist/EduAudit"
    notices(target / "LICENSES")
    shutil.copyfile(ROOT / "distribution/START.md", target / "README.md")
    output = work / "EduAudit-1.0.0-windows-x64.zip"
    archive(target, output)
    report = dict(archive=output.name, archive_bytes=output.stat().st_size, sha256=sha(output),
                  executable_sha256=sha(target / "EduAudit.exe"), python=sys.version.split()[0],
                  tools={name: distribution(name).version for name in BUILD_TOOLS})
    (work / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
