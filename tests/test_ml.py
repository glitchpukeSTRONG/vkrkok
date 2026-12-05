import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.features import NAMES, features, normalize
from app.models import ModelAdapter, current_dir
from ml.data import Seen, fingerprint
from ml.source import ranges, repository
from ml.train import fit_pair, policy, save_model


def test_sample_and_features():
    a = list(ranges(498079, 10500, "train"))
    assert a == list(ranges(498079, 10500, "train"))
    assert sum(n for _, n in a) == 10500
    assert all(x + n <= y for (x, n), (y, _) in zip(a, a[1:]))
    assert len(features(normalize(" Короткий   пример. "))) == len(NAMES) == 10
    assert repository("https://huggingface.co/datasets/org/data") == "org/data"
    with pytest.raises(ValueError):
        repository("https://example.org/x")


def test_reserved_test_ranges():
    original = list(ranges(5000, 1500, "test"))
    reserved = list(ranges(5000, 1500, "test", reserved_test=True))
    a = {i for start, n in original for i in range(start, start + n)}
    b = {i for start, n in reserved for i in range(start, start + n)}
    assert len(a) == len(b) == 1500 and a.isdisjoint(b)
    assert reserved == list(ranges(5000, 1500, "test", reserved_test=True))
    assert list(ranges(5000, 1500, "validation", True)) == list(
        ranges(5000, 1500, "validation")
    )


def test_dedup():
    seen = Seen()
    h = fingerprint("это пример нормализованного текста учебника")
    assert seen.match("a", h, "train") is None
    assert seen.match("a", h, "test") == "exact_train"
    assert seen.match("b", h ^ 17, "validation") == "near_train"


def test_fit_reload_and_leakage(tmp_path):
    # Небольшая фикстура проверяет контракт хранения. Публикуемые метрики берутся из корпуса.
    texts = [
        f"пример теорема учебный текст номер {n}"
        if n % 2
        else f"распродажа объявление товар номер {n}"
        for n in range(60)
    ]
    df = pd.DataFrame([dict(zip(NAMES, features(t))) for t in texts])
    df["text"] = texts
    df["label"] = np.arange(60) % 2
    valid = df.assign(score=99, explanation="утечка", source="домены")
    probs, fitted, _ = fit_pair(df, {"v": valid})
    for name in ("model1", "model2"):
        t, margin = policy(df.label, probs[name]["v"])
        save_model(tmp_path, name, fitted, "test", t, margin)
        first = ModelAdapter(tmp_path, name).probabilities(texts)
        np.testing.assert_allclose(first, probs[name]["v"], atol=2e-6)
        np.testing.assert_array_equal(
            first, ModelAdapter(tmp_path, name).probabilities(texts)
        )
        assert "утечка" not in fitted[0].vocabulary_


def test_released_models():
    if not Path("reports/metrics.json").exists():
        pytest.skip("Ещё нет опубликованного локального обучения")
    package = current_dir()
    report = json.loads((package / "metrics.json").read_text("utf-8"))
    for name in report["models"]:
        a = ModelAdapter(package, name)
        text = "Параметры модели оценивают по обучающей выборке. " * 5
        assert 0 <= a.predict(text)[0] <= 1
        assert a.predict(text) == ModelAdapter(package, name).predict(text)
        assert a.version == report["version"]
    prep = Path("data/prepared") / report["version"]
    if prep.exists():
        hashes = [
            set(pd.read_parquet(prep / f"{s}.parquet", columns=["sha256"]).sha256)
            for s in ("train", "validation", "test")
        ]
        assert not (
            hashes[0] & hashes[1] or hashes[1] & hashes[2] or hashes[0] & hashes[2]
        )
    if report["dataset"].get("reserved_test"):
        manifest = report["dataset"]
        total = manifest["population"]["test"]
        original = {
            i
            for start, n in ranges(total, manifest["sample"]["test"], "test")
            for i in range(start, start + n)
        }
        actual = {
            i
            for start, n in manifest["ranges"]["test"]
            for i in range(start, start + n)
        }
        assert actual and original.isdisjoint(actual)
