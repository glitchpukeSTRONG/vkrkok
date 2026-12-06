"""Диагностика состава корпуса и переноса сохранённых моделей на университетские страницы."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from app.features import NAMES, features, normalize, sufficient
from app.models import ModelAdapter, current_dir
from ml.data import Seen, fingerprint
from ml.education_experiment import digest, score

TOPICS = {
    "computing": (
        r"программирован|алгоритм|операционн\w+ систем|баз[аыуе] данн|"
        r"\bpython\b|\bsoftware\b|\balgorithm"
    ),
    "science_math": (
        r"математик|физик|геометри|биологи|генетик|хими[ия]|\bcalculus\b|\bphysics\b|\bgenome"
    ),
    "society_humanities": (
        r"истори[ияю]|политик|социологи|литератур|философ|\bhistory\b|\bpolitic|\bliterature\b"
    ),
    "business_law": (
        r"экономик|финанс|менеджмент|законодательств|судебн|\bfinance\b|\bbusiness\b|\beconomics"
    ),
    "health": r"медицин|здоровь|диагноз|заболевани|лечени[ея]|\bhealth\b|\bmedicine\b|\bdisease",
    "education_logistics": (
        r"расписани|поступлени|учебн\w+ план|регистраци|\bsyllabus\b|\boffice hours\b|\bgrading\b"
    ),
}
Q = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]


def sha_text(text):
    return hashlib.sha256(text.casefold().encode()).hexdigest()


def quantiles(values):
    return {str(q): float(x) for q, x in zip(Q, np.quantile(values, Q), strict=True)}


def topic_profile(texts):
    patterns = {key: re.compile(value, re.I) for key, value in TOPICS.items()}
    counts = Counter()
    number = 0
    for text in texts:
        present = [name for name, pattern in patterns.items() if pattern.search(text)]
        counts.update(present or ["unmatched"])
        number += 1
    return {
        name: {"count": count, "share": count / number} for name, count in sorted(counts.items())
    }


def profile(frame):
    return dict(
        n=len(frame),
        classes=dict(Counter(frame.label)),
        features={name: quantiles(frame[name]) for name in NAMES},
        topics=topic_profile(frame.text),
        limit_12000=int((frame.chars >= 11995).sum()),
    )


def raw_diagnostics(raw):
    source = json.loads((raw / "source.json").read_bytes())
    seen = Seen()
    rows = {}
    for split in ("train", "validation", "test"):
        path = raw / f"{split}.parquet"
        checksum = digest(path)
        assert checksum == source["hashes"][split]
        frame = pd.read_parquet(path)
        reasons, counts = Counter(), Counter()
        for item in frame.itertuples(index=False):
            text = normalize(item.text) if isinstance(item.text, str) else ""
            values = features(text)
            if values[0] < 100 or values[1] < 15:
                reasons["short"] += 1
            if values[6] < 0.30:
                reasons["cyrillic_below_30pct"] += 1
            if "\ufffd" in text:
                reasons["replacement_character"] += 1
            if pd.isna(item.score) or item.score not in range(6):
                reasons["invalid_label"] += 1
            if (
                not sufficient(values)
                or "\ufffd" in text
                or pd.isna(item.score)
                or item.score not in range(6)
            ):
                counts["quality"] += 1
                continue
            duplicate = seen.match(sha_text(text), fingerprint(text), split)
            counts[duplicate or "kept"] += 1
        rows[split] = dict(
            n=len(frame),
            source=dict(Counter(frame.source)),
            score=dict(
                Counter(
                    str(int(x)) if not pd.isna(x) and x in range(6) else "invalid"
                    for x in frame.score
                )
            ),
            excluded=dict(counts),
            quality_flags_nonexclusive=dict(reasons),
            sha256=checksum,
        )
    return dict(repository=source["repo"], revision=source["revision"], observed=rows)


def education_rows(root):
    cards = {r["id"]: r for r in json.loads((root / "blind_cards.json").read_bytes())}
    items = []
    for label in json.loads((root / "education_labels.json").read_bytes()):
        if label["label"] is None:
            continue
        row = cards[label["id"]]
        assert sha_text(row["text"]) == label["text_sha256"]
        items.append(
            dict(
                row,
                label=label["label"],
                genre=label["type"],
                **dict(zip(NAMES, features(row["text"]))),
            )
        )
    return pd.DataFrame(items)


def metric(y, p, threshold):
    result = score(y, (p >= threshold).astype(int))
    if len(set(y)) == 2:
        result.update(
            roc_auc=float(roc_auc_score(y, p)),
            average_precision=float(average_precision_score(y, p)),
        )
    result["brier"] = float(brier_score_loss(y, p))
    return dict(
        binary=result,
        probability=quantiles(p),
        by_label={int(i): quantiles(p[y == i]) for i in np.unique(y)},
        threshold=threshold,
        predicted_positive=int((p >= threshold).sum()),
    )


def model_diagnostics(model, cohorts):
    vocabulary = model.meta["vocabulary"]
    tokenize = model.vec.build_tokenizer()
    examples = (
        "C++",
        "C#",
        "1С:Предприятие",
        "std::vector",
        "SQL-92",
        "R",
        "C",
        "C17",
        "Ёмкость",
        "node.js",
    )
    result = dict(
        size=len(vocabulary),
        samples={word: tokenize(word.lower()) for word in examples},
        cohorts={},
    )
    for name, frame in cohorts.items():
        texts = frame.text.tolist()
        matrix = model.vec.transform(texts)
        hits = []
        for body in texts:
            words = tokenize(body.lower())
            hits.append(sum(word in vocabulary for word in words) / max(1, len(words)))
        probability = model.probabilities(texts)
        data = metric(frame.label.to_numpy(), probability, model.meta["threshold"])
        if name.startswith("web_"):
            data["predictions_by_genre"] = {
                genre: {"n": len(rows), "median": float(np.median(probability[rows.index]))}
                for genre, rows in frame.reset_index(drop=True).groupby("genre")
            }
        data.update(
            token_hit=quantiles(hits),
            nonzero=quantiles(matrix.getnnz(axis=1)),
            zero_rows=int((matrix.getnnz(axis=1) == 0).sum()),
        )
        result["cohorts"][name] = data
    return result


def score_review(train, path):
    review = json.loads(path.read_bytes())
    sample = train.sort_values("sha256").groupby("score").head(6).sort_values("sha256")
    judged = {i: label for label, rows in review["annotated"].items() for i in rows}
    assert set(judged) == set(range(1, len(sample) + 1))
    cross = {}
    disagreements = 0
    for i, initial in enumerate(sample.score, 1):
        human = judged[i]
        cross.setdefault(int(initial), Counter())[human] += 1
        disagreements += human in {"0", "1"} and int(human) != int(initial >= 3)
    return dict(
        sample=len(sample),
        assessed=sum(v != "uncertain" for v in judged.values()),
        disagreements=disagreements,
        counts_by_machine_score=cross,
        criteria=review["protocol"],
        reference_sha256=digest(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "prepared", "web", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--score-review", type=Path)
    opts = parser.parse_args()
    audit = raw_diagnostics(opts.raw)
    package = current_dir()
    corpora = {
        f"corpus_{s}": pd.read_parquet(opts.prepared / f"{s}.parquet")
        for s in ("train", "validation", "test")
    }
    for name, frame in corpora.items():
        s = name.removeprefix("corpus_")
        assert len(frame) == audit["observed"][s]["excluded"]["kept"]
    corpora["web_all"] = web = education_rows(opts.web)
    for lang in ("ru", "en", "other"):
        rows = web[web.language == lang]
        if len(rows):
            corpora["web_" + lang] = rows
    summary = dict(
        active_package=package.name,
        data=audit,
        profiles={name: profile(df) for name, df in corpora.items()},
        annotation=("Исходные scores автоматические. Тематические доли рассчитаны по словарю."),
        models={
            arm: model_diagnostics(ModelAdapter(package, arm), corpora)
            for arm in ("model1", "model2")
        },
    )
    if opts.score_review:
        summary["score_review"] = score_review(corpora["corpus_train"], opts.score_review)
    opts.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
