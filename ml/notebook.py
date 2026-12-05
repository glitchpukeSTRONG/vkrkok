"""Собирает автономную тетрадь из тех же исходников, которые проверены локально."""

import json
from pathlib import Path

from app.models import AUTHOR_NAME, THESIS_TITLE


def build(root=Path(".")):
    cells = []

    def cell(kind, source):
        data = {
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
            "id": f"eduaudit-{len(cells):02}",
        }
        if kind == "code":
            data.update(outputs=[], execution_count=None)
        cells.append(data)

    def md(text):
        cell("markdown", text)

    def code(text):
        cell("code", text)

    md(
        "# EduAudit · оценка образовательной ценности страницы\n\n"
        f"**ФИО** — {AUTHOR_NAME}.\n\n"
        f"**Тема ВКР** — «{THESIS_TITLE}».\n\n"
        "Тетрадь воспроизводит обучение двух классификаторов образовательного текста. "
        "Эксперимент использует метки корпуса и фиксированное разбиение. "
        "Выполняйте ячейки последовательно в новой среде Colab."
    )
    md(
        "## Среда\n\nЛокальный протокол получен на CPU под Python 3.12. "
        "В Colab выберите совместимую среду. После установки запустите следующие ячейки. "
        "Если Colab попросит перезапустить сеанс, перезапустите и продолжите со следующей ячейки."
    )
    needed = {
        "numpy",
        "scipy",
        "scikit-learn",
        "catboost",
        "requests",
        "urllib3",
        "pyarrow",
        "pandas",
        "matplotlib",
        "threadpoolctl",
    }
    versions = [
        s
        for s in (root / "requirements.txt").read_text("utf-8-sig").splitlines()
        if s.split("==")[0].lower() in needed
    ]
    code("%pip install -q " + " ".join(versions))
    code(
        "from pathlib import Path\nimport sys, platform, subprocess\n"
        "print(sys.version, platform.platform())\n"
        "from shutil import which\nif which('nvidia-smi'):\n"
        "    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])\n"
        "for directory in ('app','ml'):\n    Path(directory).mkdir(exist_ok=True)\n"
        "    (Path(directory) / '__init__.py').touch()"
    )
    for p in (
        "app/features.py",
        "app/models.py",
        "ml/source.py",
        "ml/data.py",
        "ml/train.py",
    ):
        md("### " + p + "\n\nИсходный модуль локальной версии EduAudit.")
        code(f"%%writefile {p}\n" + (root / p).read_text("utf-8"))
    md(
        "## Загрузка и проверка корпуса\n\nОткрытый URL, фиксированный SHA "
        "и случайный блок из каждого интервала split. 10 500 / 1 500 / 1 500 строк "
        "до фильтрации. Повторный запуск проверяет кэш."
    )
    code(
        "from ml.source import REPO, REV, download\nimport pandas as pd\n"
        "url = 'https://huggingface.co/datasets/' + REPO\n"
        "raw = download(url, REV, reserved_test=True)\n"
        "print(pd.read_parquet(raw / 'train.parquet', columns=['score','source']).value_counts())"
    )
    md(
        "## Обучение и оценка\n\nВнутри run выполняются очистка, поиск близких дубликатов, "
        "три стратифицированных разбиения train и абляция числовых признаков. На validation "
        "выбираются пороги и основная модель. На test считаются итоговые метрики. "
        "Записываются длительности fit и инференса. Для стека опубликованных моделей "
        "оставьте CPU. Для замера с T4 выберите ускоритель GPU в Colab и установите "
        "CAT_DEVICE = 'GPU'. TF-IDF, SVD и логистическая регрессия используют CPU "
        "в обоих режимах. У GPU CatBoost возможны небольшие различия между запусками."
    )
    code(
        "from IPython.display import display\n"
        "from ml.train import run\nCAT_DEVICE = 'CPU'  # Для CatBoost на T4 задайте 'GPU'.\n"
        "metrics = run(url, REV, cat_device=CAT_DEVICE)\n"
        "display(pd.DataFrame(metrics['cv']).T)\n"
        "display(pd.DataFrame([{ 'модель': name, 'split': split, "
        "'accuracy': m[split]['accuracy'], 'macro-F1': m[split]['macro_f1'], "
        "'fit, с': m['fit_seconds']} for name,m in metrics['models'].items() "
        "for split in ('train','validation','test')]))"
    )
    code(
        "from IPython.display import Image, display\n"
        "folder = Path('reports/figures') / metrics['version']\n"
        "for plot in ('features','confusion'):\n"
        "    display(Image(filename=str(folder / f'{plot}.png')))\n"
        "for name, m in metrics['models'].items():\n"
        "    print(name)\n    display(pd.DataFrame(m['test']['per_class']).T)\n"
        "    display(pd.DataFrame(m['errors']).head())"
    )
    md(
        "## Выгрузка\n\nАрхив содержит компоненты инференса, отчёты и манифест выборки. "
        "Сырые строки и подготовленные Parquet доступны отдельно в data/ в текущем сеансе. "
        "В Colab начнётся загрузка архива. В локальном Jupyter отобразится ссылка."
    )
    code(
        "from zipfile import ZipFile, ZIP_DEFLATED\n"
        "version = metrics['version']\n"
        "package = Path('models') / version\n"
        "figures = Path('reports/figures') / version\n"
        "archive = Path('eduaudit-models.zip')\n"
        "with ZipFile(archive, 'w', ZIP_DEFLATED) as out:\n"
        "    for folder in (package, figures):\n"
        "        for path in sorted(folder.rglob('*')):\n"
        "            if path.is_file(): out.write(path)\n"
        "    out.write(package / 'metrics.json', 'reports/metrics.json')\n"
        "try:\n"
        "    from google.colab import files\n"
        "except ImportError:\n"
        "    from IPython.display import FileLink\n"
        "    display(FileLink(str(archive)))\n"
        "else:\n"
        "    files.download(str(archive))"
    )
    notebook = dict(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        nbformat=4,
        nbformat_minor=5,
    )
    dest = root / "notebooks" / "train.ipynb"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    build()
