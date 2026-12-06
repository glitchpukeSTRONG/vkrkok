"""Проверяет минимальный объём видимого текста для кандидата LinearSVC."""

import argparse
from pathlib import Path

import numpy as np

from app.features import features
from ml.domain_trial import content, load, paired_clusters, targets, write
from ml.education_experiment import digest, score
from ml.svc_assurance import calibrated, load_candidate, select, selective, shard

MIN_WORDS = (15, 40, 60, 90, 120)
PREFIX_WORDS = (9, 35)


def enough(text, minimum):
    chars, words, *_ = features(text)
    return chars >= 100 and words >= minimum


def evaluate_limits(rows, model, policy, sizes):
    y = targets(rows)
    predictions = calibrated(model.margins(rows), policy["cal"])
    baseline = content(rows)
    projections = {
        n: [" ".join(row["text"].split()[:n]) for row in rows] for n in PREFIX_WORDS
    }
    limits = []
    for minimum in sizes:
        readable = np.array([enough(row["text"], minimum) for row in rows])
        outcomes = select(predictions, policy["center"], policy["width"], readable)
        limits.append({
            "min_words": minimum,
            "intact": selective(y, outcomes, baseline),
            "intact_rejected_by_length": int((~readable).sum()),
            "synthetic_prefix_rejected_by_length": {
                n: sum(not enough(value, minimum) for value in texts)
                for n, texts in projections.items()
            },
        })
    return limits


def fix_limit(limits, total):
    first = limits[0]["intact"]
    for row in limits[1:]:
        intact = row["intact"]
        if (intact["coverage"] >= .9
                and intact["full_positive_recall"] >= first["full_positive_recall"]
                and row["synthetic_prefix_rejected_by_length"][35] == total):
            return row["min_words"]
    return None


def pilot(tune, manifest_path, package, policy_path, output):
    if output.exists():
        raise FileExistsError(output)
    policy = load(policy_path)
    if (digest(manifest_path) != policy["cohort_manifest_sha256"]
            or digest(package / "svc.json") != policy["package_metadata_sha256"]):
        raise ValueError("Изменились входы зафиксированной политики")
    rows = shard(tune, "tune", load(manifest_path))
    limits = evaluate_limits(rows, load_candidate(package), policy, MIN_WORDS)
    write(output, dict(
        fixed_words=fix_limit(limits, len(rows)), study_rows=len(rows),
        tuning_shard_sha256=digest(tune / "tune.json"), policy_sha256=digest(policy_path),
        results=limits,
    ))


def check(data, manifest_path, package, policy_path, pilot_path, output):
    if output.exists():
        raise FileExistsError(output)
    manifest, policy, selected = map(load, (manifest_path, policy_path, pilot_path))
    if (digest(data) != manifest["test_sha256"] or digest(policy_path) != selected["policy_sha256"]
            or digest(package / "svc.json") != policy["package_metadata_sha256"]):
        raise ValueError("Изменились входы независимой проверки")
    rows = load(data)
    if len(rows) != manifest["total"] or any(r["language"] != "ru" for r in rows):
        raise ValueError("Изменился состав русскоязычной выборки")
    model = load_candidate(package)
    minimum = selected["fixed_words"]
    levels = (MIN_WORDS[0], minimum) if minimum is not None else (MIN_WORDS[0],)
    y = targets(rows)
    values = (model.margins(rows) >= model.threshold).astype(int)
    baseline = content(rows)
    measured = evaluate_limits(rows, model, policy, levels)
    known_short = [row for row in rows if not enough(row["text"], levels[-1])]
    write(output, dict(
        test_sha256=digest(data), frozen_limit_sha256=digest(pilot_path),
        results=measured, full_candidate=score(y, values), heuristic=score(y, baseline),
        majority=score(y, np.zeros(len(y), dtype=int)),
        paired_interval=paired_clusters(y, values, baseline, rows),
        native_short={str(c): sum(r["label"] == c for r in known_short) for c in (0, 1)},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        pilot(args.data, args.manifest, args.package, args.policy, args.output)
    else:
        if not args.pilot:
            parser.error("Для независимой проверки требуется закреплённый файл --pilot")
        check(args.data, args.manifest, args.package, args.policy, args.pilot, args.output)


if __name__ == "__main__":
    main()
