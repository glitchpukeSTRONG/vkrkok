"""Очистка по фиксированным правилам. При совпадении сохраняется более ранний split."""

import re
import zlib
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
import pandas as pd

from app.features import NAMES, features, normalize, sufficient
from ml.source import SIZES, digest, json_file


def fingerprint(text):
    # SimHash по парам соседних слов. Два CRC с разными строками дают 64 бита.
    tokens = re.findall(r"\w+", text.lower())
    pairs = {f"{a} {b}".encode() for a, b in zip(tokens, tokens[1:])}
    hashes = np.fromiter(
        ((zlib.crc32(p) << 32) | zlib.crc32(p[::-1]) for p in pairs), dtype=np.uint64
    )
    bits = np.unpackbits(hashes.view(np.uint8)).reshape(-1, 64)
    return int.from_bytes(
        np.packbits(bits.sum(axis=0) * 2 >= len(pairs)).tobytes(), "big"
    )


class Seen:
    def __init__(self):
        self.hashes = {}
        self.bands = defaultdict(list)

    def match(self, exact, sim, split):
        if exact in self.hashes:
            return f"exact_{self.hashes[exact]}"
        # При расстоянии Хэмминга <=3 одна из четырёх полос совпадает целиком.
        keys = [(i, (sim >> (i * 16)) & 65535) for i in range(4)]
        for key in keys:
            for other, origin in self.bands[key]:
                if (sim ^ other).bit_count() <= 3:
                    return f"near_{origin}"
        self.hashes[exact] = split
        for key in keys:
            self.bands[key].append((sim, split))
        return None


def prepare(raw, dest):
    dest.mkdir(parents=True, exist_ok=True)
    eda, frames, seen = {}, {}, Seen()
    for split in SIZES:
        df = pd.read_parquet(raw / f"{split}.parquet")
        rows, rejected = [], Counter()
        for row in df.itertuples(index=False):
            text = normalize(row.text) if isinstance(row.text, str) else ""
            nums = features(text)
            if (
                not sufficient(nums)
                or "\ufffd" in text
                or pd.isna(row.score)
                or row.score not in range(6)
            ):
                rejected["quality"] += 1
                continue
            key = sha256(text.casefold().encode()).hexdigest()
            duplicate = seen.match(key, fingerprint(text), split)
            if duplicate:
                rejected[duplicate] += 1
                continue
            rows.append(
                dict(
                    text=text,
                    label=int(row.score >= 3),
                    sha256=key,
                    score=int(row.score),
                    source=row.source,
                    source_row=row.source_row,
                    source_split=row.source_split,
                    **dict(zip(NAMES, nums)),
                )
            )
        clean = pd.DataFrame(rows)
        if clean.empty or clean.label.nunique() != 2:
            raise ValueError(f"{split}: после очистки нужны оба класса")
        path = dest / f"{split}.parquet"
        clean.to_parquet(path, index=False)
        frames[split] = clean
        eda[split] = dict(
            raw=len(df),
            kept=len(clean),
            rejected=dict(rejected),
            raw_scores=df.score.value_counts().sort_index().to_dict(),
            scores=clean.score.value_counts().sort_index().to_dict(),
            sources=clean.source.value_counts().to_dict(),
            raw_sources=df.source.value_counts().to_dict(),
            classes=clean.label.value_counts().sort_index().to_dict(),
            sha256=digest(path),
        )
    correlations = (
        frames["train"][list(NAMES)].corrwith(frames["train"].label).fillna(0)
    )
    json_file(
        dest / "eda.json", {"splits": eda, "train_pearson": correlations.to_dict()}
    )
    return frames
