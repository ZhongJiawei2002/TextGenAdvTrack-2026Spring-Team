from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evasion.text_features import feature_dict


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)

STAT_KEYS = [
    "log_len",
    "sent_count",
    "avg_sent_len",
    "sent_cv",
    "lex_div",
    "rep4",
    "newline",
    "comma",
    "period",
    "quote",
    "dash",
    "colon",
    "cjk",
    "latin",
    "digit",
    "space",
    "punct",
    "other",
]


def stable_hash(text: str, dim: int) -> int:
    return zlib.crc32(text.encode("utf-8")) % dim


def sparse_feature_counter(text: str, hash_dim: int) -> Counter[int]:
    text = str(text)
    lower = text.lower()
    counts: Counter[int] = Counter()

    # Character n-grams are robust to tokenization and deliberate misspellings.
    step = max(1, len(lower) // 1200)
    for n in (3, 4, 5):
        if len(lower) >= n:
            for i in range(0, len(lower) - n + 1, step):
                counts[stable_hash(f"c{n}:{lower[i:i+n]}", hash_dim)] += 1.0

    words = _WORD_RE.findall(lower)
    for n in (1, 2):
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                counts[stable_hash(f"w{n}:{' '.join(words[i:i+n])}", hash_dim)] += 1.0

    stats = feature_dict(text)
    offset = hash_dim
    for j, key in enumerate(STAT_KEYS):
        counts[offset + j] = float(stats.get(key, 0.0))
    return counts


def normalized_items(text: str, hash_dim: int) -> tuple[np.ndarray, np.ndarray]:
    counts = sparse_feature_counter(text, hash_dim)
    norm = math.sqrt(sum(float(v) * float(v) for v in counts.values())) or 1.0
    cols = np.fromiter(counts.keys(), dtype=np.int64)
    vals = np.fromiter((float(v) / norm for v in counts.values()), dtype=np.float32)
    return cols, vals


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = float(ranks[labels == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float | int]:
    labels = labels.astype(int)
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    acc = (tp + tn) / max(len(labels), 1)
    return {
        "auc_human_positive": float(auc_score(labels, probs)),
        "acc": float(acc),
        "f1": float(f1),
        "precision_human_positive": float(prec),
        "recall_human_positive": float(rec),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@dataclass
class MageDetector:
    weights: np.ndarray
    bias: float
    hash_dim: int
    metadata: dict

    @property
    def total_dim(self) -> int:
        return self.hash_dim + len(STAT_KEYS)

    def prob_human_one(self, text: str) -> float:
        cols, vals = normalized_items(text, self.hash_dim)
        logit = float(self.weights[cols] @ vals + self.bias)
        return float(sigmoid(logit))

    def prob_human(self, texts: list[str]) -> np.ndarray:
        out = np.empty(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i] = self.prob_human_one(text)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights.astype(np.float32),
            bias=np.array([self.bias], dtype=np.float32),
            hash_dim=np.array([self.hash_dim], dtype=np.int64),
            metadata=json.dumps(self.metadata, ensure_ascii=False),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MageDetector":
        data = np.load(Path(path), allow_pickle=False)
        metadata_raw = str(data["metadata"].item())
        return cls(
            weights=data["weights"].astype(np.float32),
            bias=float(data["bias"][0]),
            hash_dim=int(data["hash_dim"][0]),
            metadata=json.loads(metadata_raw),
        )


def standardize_scores(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    scale = max(mad * 1.4826, 1e-9)
    return np.clip((arr - median) / scale, -6.0, 6.0)
