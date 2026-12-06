"""Калибровка и независимая проверка кандидата EduAudit с отказом от ответа."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from app.audit import inspect_page
from app.features import features, normalize
from app.fetcher import Reply
from ml.domain_trial import (
    SEED, content, create_transforms, load, paired_clusters, targets, texts, write,
)
from ml.education_experiment import digest, score
from ml.svc_release import CONTROL

WIDTHS = tuple(value / 40 for value in range(11))
MIN_COVERAGE = 0.70
MIN_RISK_REDUCTION = 0.02
NAVIGATION = (
    "Home Course Overview Lectures Notes Assignments Calendar Deadlines Resources Syllabus "
    "Office Hours Readings Help Contact Previous Next Search | "
)
MIXED_NAVIGATION = (
    "Главная English Русский Каталог Courses Учебный план Grades Оценки Новости "
    "Поддержка Help Войти Login Материалы Assignments Следующая страница. "
)
SERVICE_HTML = {
    "login": '<main><h1>Sign in</h1><form><input type="password"></form></main>',
    "browser_challenge_message": "<main><h1>Just a moment…</h1>Verify you are human.</main>",
    "browser_challenge_unrecognized_title": (
        "<main><h1>Checking your browser</h1><p>Just a moment...</p></main>"
    ),
    "missing": "<main><h1>Page not found</h1><p>The page you requested could not be found.</p></main>",
    "empty": "<html><title>Lecture notes</title><script src='index.js'></script></html>",
}


@dataclass(frozen=True)
class Candidate:
    estimator: TfidfVectorizer
    weights: np.ndarray
    intercept: float
    threshold: float

    def margins(self, rows):
        return np.asarray(self.estimator.transform(texts(rows)) @ self.weights) + self.intercept


def load_candidate(root):
    metadata = load(root / "svc.json")
    payload = root / "svc.npz"
    if (metadata["format"] != 1 or metadata["control_commit"] != CONTROL
            or metadata["score_type"] != "decision_function"
            or digest(payload) != metadata["payload_sha256"]):
        raise ValueError("Пакет не соответствует контрольной модели")
    vocab = metadata["vocabulary"]
    n = len(vocab)
    if not 0 < n <= 32000 or set(vocab.values()) != set(range(n)):
        raise ValueError("Некорректный словарь кандидата")
    with np.load(payload, allow_pickle=False) as arrays:
        idf, weights = arrays["idf"], arrays["weights"]
    intercept, threshold = metadata["intercept"], metadata["threshold"]
    if (idf.shape != (n,) or weights.shape != (n,) or idf.dtype != np.float32
            or not np.isfinite(idf).all() or not np.isfinite(weights).all()
            or not np.isfinite([intercept, threshold]).all() or np.any(idf < 1)):
        raise ValueError("Некорректные числовые артефакты кандидата")
    transformer = create_transforms()["char"].set_params(vocabulary=vocab)
    transformer.idf_ = idf
    return Candidate(transformer, weights, intercept, threshold)


def shard(root, split, manifest):
    path = root / f"{split}.json"
    if digest(path) != manifest["shard_sha256"][path.name]:
        raise ValueError(f"Изменилась контрольная сумма {split}")
    rows = load(path)
    if {r["host"] for r in rows} != set(manifest["cohorts"][split]["hosts"]):
        raise ValueError(f"Состав доменов {split} изменился")
    return rows


def verify_groups(manifest):
    groups = [set(manifest["cohorts"][p]["hosts"]) for p in ("calibration", "tune", "holdout")]
    if (manifest["control"] != CONTROL
            or len(set().union(*groups)) != sum(map(len, groups))):
        raise ValueError("Некорректная контрольная версия или пересечение доменов")


def calibration(margins, y):
    model = LogisticRegression(C=1, random_state=SEED).fit(margins.reshape(-1, 1), y)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        raise ValueError("Калибровка не сохранила порядок оценок SVM")
    return {"slope": slope, "intercept": float(model.intercept_[0]), "reference_prevalence": float(y.mean())}


def calibrated(margins, params):
    return expit(params["slope"] * margins + params["intercept"])


def select(p, center, width, enough=None):
    decisions = (p >= center).astype(int)
    rejected = (p >= center - width) & (p < center + width)
    if enough is not None:
        rejected |= ~enough
    decisions[rejected] = -1
    return decisions


def selective(y, prediction, baseline):
    accept = prediction != -1
    metrics = score(y, prediction)
    return dict(
        coverage=float(accept.mean()), risk=1 - metrics["accuracy"] if accept.any() else None,
        accepted=metrics, rejected_by_label=[int(((y == c) & ~accept).sum()) for c in (0, 1)],
        full_positive_recall=float(((prediction == 1) & (y == 1)).sum() / y.sum()) if y.sum() else None,
        heuristic_on_accepted=score(y[accept], baseline[accept]),
    )


def probability_report(y, p, reference):
    groups = np.minimum((5 * p).astype(int), 4)
    bins = []
    for i in range(5):
        mask = groups == i
        bins.append(dict(lower=i / 5, upper=(i + 1) / 5, n=int(mask.sum()),
                         mean_probability=float(p[mask].mean()) if mask.any() else None,
                         positive_rate=float(y[mask].mean()) if mask.any() else None))
    return dict(brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])),
                reference_brier=float(brier_score_loss(y, np.full(len(y), reference))),
                reference_log_loss=float(log_loss(y, np.full(len(y), reference), labels=[0, 1])), bins=bins)


def width_report(y, p, center, baseline):
    return [dict(width=width, **selective(y, select(p, center, width), baseline)) for width in WIDTHS]


def fixed_width(curve):
    initial = curve[0]["risk"]
    for item in curve[1:]:
        matrix = item["accepted"]
        if (item["coverage"] >= MIN_COVERAGE and item["risk"] is not None
                and initial - item["risk"] >= MIN_RISK_REDUCTION
                and matrix["tp"] + matrix["fp"] and matrix["tn"] + matrix["fn"]):
            return item["width"]
    return None


def fit(cohorts, manifest_path, package, output):
    if {p.name for p in cohorts.iterdir()} != {"calibration.json", "tune.json"}:
        raise ValueError("При подборе допускаются только файлы калибровки и выбора порога")
    if output.exists():
        raise FileExistsError(output)
    manifest = load(manifest_path)
    verify_groups(manifest)
    model = load_candidate(package)
    cal, tune = (shard(cohorts, part, manifest) for part in ("calibration", "tune"))
    params = calibration(model.margins(cal), targets(cal))
    center = float(calibrated(model.threshold, params))
    y = targets(tune)
    p = calibrated(model.margins(tune), params)
    curve = width_report(y, p, center, content(tune))
    write(output, dict(
        control=CONTROL, cohort_manifest_sha256=digest(manifest_path),
        package_metadata_sha256=digest(package / "svc.json"),
        cal=params, center=center, width=fixed_width(curve), tune_curve=curve,
        tune_calibration=probability_report(y, p, params["reference_prevalence"]),
    ))


def sufficient_text(value):
    chars, words, *_ = features(value)
    return chars >= 100 and words >= 15


def stress(model, rows, params, width):
    def transform(mode, row):
        body = row["text"]
        if mode == "short":
            return normalize(" ".join(body.split()[:9]))
        if mode == "intro_only":
            return normalize(" ".join(body.split()[:35]))
        if mode == "navigation":
            return normalize(NAVIGATION * 4 + body)
        return normalize(MIXED_NAVIGATION * 4 + body)

    y = targets(rows)
    p0 = model.margins(rows) >= model.threshold
    report = {}
    for mode in ("short", "intro_only", "navigation", "mixed_navigation"):
        changed = [row | {"text": transform(mode, row)} for row in rows]
        enough = np.array([sufficient_text(row["text"]) for row in changed])
        margins = model.margins(changed)
        p = calibrated(margins, params["cal"])
        report[mode] = dict(
            raw_sign_changes=int(((margins >= model.threshold) != p0).sum()),
            insufficient=int((~enough).sum()),
            base_policy=selective(y, select(p, params["center"], width, enough), content(changed)),
        )
    report["service_html"] = {}
    class Recorded:
        def __init__(self, html):
            self.body = html.encode()

        def fetch(self, url, _):
            return Reply(url, 200, {"content-type": "text/html; charset=utf-8"}, self.body)

    class Spy:
        name, version = "service-control", "1"
        calls = 0

        def predict(self, _):
            self.calls += 1
            return 0.5, "Ручная проверка"

    for case, html in SERVICE_HTML.items():
        spy = Spy()
        result, _ = inspect_page(1, "https://example.org/contents", Recorded(html), spy, Event())
        report["service_html"][case] = dict(access=result.access, outcome=result.outcome,
                                            inference_calls=spy.calls,
                                            probability_emitted=result.probability is not None)
    return report


def evaluate(cohorts, manifest_path, package, fit_path, output):
    if output.exists():
        raise FileExistsError(output)
    frozen, manifest = load(fit_path), load(manifest_path)
    verify_groups(manifest)
    if (frozen["cohort_manifest_sha256"] != digest(manifest_path)
            or frozen["package_metadata_sha256"] != digest(package / "svc.json")):
        raise ValueError("Входы изменились после настройки калибровки")
    model = load_candidate(package)
    test = shard(cohorts, "holdout", manifest)
    y, heuristic = targets(test), content(test)
    margins = model.margins(test)
    predicted = (margins >= model.threshold).astype(int)
    p = calibrated(margins, frozen["cal"])
    selected = frozen["width"]
    decided = select(p, frozen["center"], selected if selected is not None else 0)
    card = selective(y, decided, heuristic)
    group = np.array([r["language"] == "en" for r in test])
    groups = {r["host"] for r in test if r["language"] == "en" and r["label"] == 1}
    language_metrics = {
        lang: dict(labels=dict(Counter(y[mask].tolist())), candidate=score(y[mask], predicted[mask]),
                   heuristic=score(y[mask], heuristic[mask]))
        for lang, mask in (("en", group), ("ru", ~group))
    }
    candidate, baseline = score(y, predicted), score(y, heuristic)
    interval = paired_clusters(y, predicted, heuristic, test)
    conditions = {
        "delta_macro_f1_at_least_point_02": candidate["macro_f1"] - baseline["macro_f1"] >= 0.02,
        "domain_interval_above_zero": bool(interval and interval["ci95"][0] > 0),
        "recall_not_lower": candidate["recall"] >= baseline["recall"],
        "english_coverage_of_both_classes_and_domains": len(groups) >= 3 and min(
            language_metrics["en"]["labels"].values()) >= 10,
        "russian_coverage_of_both_classes": min(language_metrics["ru"]["labels"].get(k, 0)
                                               for k in (0, 1)) >= 10,
        "abstention_verified": (selected is not None and card["coverage"] >= MIN_COVERAGE
                                and 1 - candidate["accuracy"] - card["risk"] >= MIN_RISK_REDUCTION
                                and card["full_positive_recall"] >= baseline["recall"]),
    }
    write(output, dict(
        fitting_sha256=digest(fit_path), test_sha256=manifest["shard_sha256"]["holdout.json"],
        baseline=baseline, full_candidate=candidate, majority=score(y, np.zeros(len(y), dtype=int)),
        delta_macro_f1=candidate["macro_f1"] - baseline["macro_f1"], domain_interval=interval,
        languages=language_metrics, english_positive_domains=sorted(groups), gates=conditions,
        selected_width=selected, selective_policy=card if selected is not None else None,
        descriptive_risk_curve=width_report(y, p, frozen["center"], heuristic),
        calibration=probability_report(y, p, frozen["cal"]["reference_prevalence"]),
        stress=stress(model, test, frozen, selected if selected is not None else 0),
    ))
    write(output.with_name("predictions.local.json"), {
        row["id"]: dict(label=int(y[i]), margin=float(margins[i]), calibrated=float(p[i]),
                        decision=int(decided[i]), heuristic=int(heuristic[i]))
        for i, row in enumerate(test)
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        if args.stage == "fit":
            fit(args.data, args.manifest, args.package, args.policy)
        else:
            if not args.output:
                parser.error("Для независимой проверки требуется --output")
            evaluate(args.data, args.manifest, args.package, args.policy, args.output)


if __name__ == "__main__":
    main()
