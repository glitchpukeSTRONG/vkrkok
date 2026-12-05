"""Загрузка и инференс классификаторов EduAudit.

ФИО — Кустарев Георгий Андреевич.
Тема ВКР — «Интеллектуальный анализ и классификация веб-сайтов».
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from app.features import normalize, numeric_matrix

AUTHOR_NAME = "Кустарев Георгий Андреевич"
THESIS_TITLE = "Интеллектуальный анализ и классификация веб-сайтов"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def vectorizer(vocabulary=None):
    return TfidfVectorizer(
        max_features=10000,
        min_df=2,
        sublinear_tf=True,
        ngram_range=(1, 2),
        dtype=np.float32,
        vocabulary=vocabulary,
    )


class ModelAdapter:
    def __init__(self, path, name):
        if name not in ("model1", "model2"):
            raise ValueError("Неизвестная модель")
        self.name = name
        self.meta = read_json(path / f"{name}.json")
        self.version = self.meta["version"]
        components = [f"{name}.npz"]
        if name == "model2":
            components.append("model2.cbm")
        for filename in components:
            if (
                hashlib.sha256((path / filename).read_bytes()).hexdigest()
                != self.meta["files"][filename]
            ):
                raise ValueError(f"Нарушена целостность {filename}")
        self.vec = vectorizer(self.meta["vocabulary"])
        with np.load(path / f"{name}.npz", allow_pickle=False) as arrays:
            self.vec.idf_ = arrays["idf"]
            self.weights = arrays["weights"]
        if name == "model2":
            from catboost import CatBoostClassifier

            self.cat = CatBoostClassifier()
            self.cat.load_model(str(path / "model2.cbm"))

    def probabilities(self, texts):
        clean = [normalize(t) for t in texts]
        x = self.vec.transform(clean)
        if self.name == "model1":
            return expit(x @ self.weights + self.meta["intercept"])
        z = np.column_stack((x @ self.weights.T, numeric_matrix(clean)))
        return self.cat.predict_proba(z, thread_count=2)[:, 1]

    def predict(self, text):
        p = float(self.probabilities([text])[0])
        threshold = self.meta["threshold"]
        if abs(p - threshold) <= self.meta["margin"]:
            decision = "Ручная проверка"
        elif p >= threshold:
            decision = "Повышенная образовательная ценность"
        else:
            decision = "Кандидат на пересмотр"
        return p, decision


def current_dir(root=Path("models")):
    current = read_json(root.parent / "reports" / "metrics.json")["version"]
    if not re.fullmatch(r"[a-f0-9]{32}", current):
        raise ValueError("Некорректная версия моделей")
    return root / current
