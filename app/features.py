"""Одинаковые входы для подготовки корпуса и оценки HTML."""

import re
import unicodedata

import numpy as np

MAX_CHARS = 12000
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
CYR = re.compile("[а-яё]", re.I)
NAMES = (
    "chars",
    "words",
    "sentences",
    "mean_word",
    "unique_share",
    "digit_share",
    "cyrillic_share",
    "punct_share",
    "space_share",
    "words_per_sentence",
)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())[:MAX_CHARS].rstrip()


def features(text):
    tokens = WORDS.findall(text.lower())
    chars, words = max(1, len(text)), len(tokens)
    sentences = max(1, len(re.findall(r"[.!?…]+(?:\s|$)", text)))
    return [
        len(text),
        words,
        sentences,
        sum(map(len, tokens)) / max(1, words),
        len(set(tokens)) / max(1, words),
        sum(c.isdigit() for c in text) / chars,
        len(CYR.findall(text)) / chars,
        sum(unicodedata.category(c).startswith("P") for c in text) / chars,
        sum(c.isspace() for c in text) / chars,
        words / sentences,
    ]


def sufficient(values):
    return values[0] >= 100 and values[1] >= 15 and values[6] >= 0.30


def numeric_matrix(texts):
    return np.asarray([features(t) for t in texts], dtype=np.float32)
