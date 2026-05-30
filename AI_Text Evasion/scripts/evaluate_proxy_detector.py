from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.text_features import feature_dict


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-val-csv", required=True)
    parser.add_argument("--attacked-val-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--hash-dim", type=int, default=262144)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--l2", type=float, default=2e-5)
    return parser.parse_args()


def prompt_fold(prompt: str, folds: int = 5) -> int:
    digest = hashlib.md5(prompt.encode("utf-8")).hexdigest()
    return int(digest, 16) % folds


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


def stable_hash(text: str, dim: int) -> int:
    return zlib.crc32(text.encode("utf-8")) % dim


def text_features_for_proxy(text: str, dim: int) -> Counter[int]:
    text = str(text)
    lower = text.lower()
    counts: Counter[int] = Counter()
    step = max(1, len(lower) // 1200)
    for n in (3, 4, 5):
        if len(lower) >= n:
            for i in range(0, len(lower) - n + 1, step):
                counts[stable_hash(f"c{n}:{lower[i:i+n]}", dim)] += 1
    words = _WORD_RE.findall(lower)
    for n in (1, 2):
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                counts[stable_hash(f"w{n}:{' '.join(words[i:i+n])}", dim)] += 1
    stats = feature_dict(text)
    offset = dim
    stat_items = [
        "log_len",
        "sent_count",
        "avg_sent_len",
        "sent_cv",
        "lex_div",
        "rep4",
        "newline",
        "comma",
        "period",
        "space",
        "punct",
        "other",
    ]
    for j, key in enumerate(stat_items):
        counts[offset + j] = float(stats.get(key, 0.0))
    return counts


def vectorize(texts: list[str], dim: int) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    total_dim = dim + 12
    for row, text in enumerate(texts):
        counts = text_features_for_proxy(text, dim)
        norm = math.sqrt(sum(float(v) * float(v) for v in counts.values())) or 1.0
        for col, value in counts.items():
            rows.append(row)
            cols.append(col)
            vals.append(float(value) / norm)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), total_dim))


def train_sgd(
    matrix: sparse.csr_matrix,
    labels: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(20260526)
    weights = np.zeros(matrix.shape[1], dtype=np.float32)
    bias = 0.0
    indices = np.arange(matrix.shape[0])
    for epoch in range(epochs):
        rng.shuffle(indices)
        step_lr = lr / math.sqrt(epoch + 1)
        for idx in indices:
            row = matrix.getrow(int(idx))
            logit = float((row @ weights).item() + bias)
            prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
            err = prob - float(labels[idx])
            weights *= 1.0 - step_lr * l2
            weights[row.indices] -= step_lr * err * row.data
            bias -= step_lr * err
    return weights, float(bias)


def predict(matrix: sparse.csr_matrix, weights: np.ndarray, bias: float) -> np.ndarray:
    logits = matrix @ weights + bias
    logits = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.raw_val_csv)
    attacked = pd.read_csv(args.attacked_val_csv)
    if len(raw) != len(attacked):
        raise ValueError("raw and attacked validation files must have the same length")
    if not raw["prompt"].equals(attacked["prompt"]):
        raise ValueError("prompt column changed in attacked validation file")

    labels = raw["label"].astype(int).values  # official: human label=1
    folds = np.array([prompt_fold(str(prompt)) for prompt in raw["prompt"]])
    train_mask = folds != 0
    eval_mask = folds == 0

    train_texts = raw.loc[train_mask, "text"].astype(str).tolist()
    raw_eval_texts = raw.loc[eval_mask, "text"].astype(str).tolist()
    attacked_eval_texts = attacked.loc[eval_mask, "text"].astype(str).tolist()

    print(f"Vectorizing train={len(train_texts)}, eval={len(raw_eval_texts)}", flush=True)
    train_x = vectorize(train_texts, args.hash_dim)
    raw_eval_x = vectorize(raw_eval_texts, args.hash_dim)
    attacked_eval_x = vectorize(attacked_eval_texts, args.hash_dim)
    train_y = labels[train_mask]
    eval_y = labels[eval_mask]

    print("Training proxy detector", flush=True)
    weights, bias = train_sgd(
        train_x,
        train_y,
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
    )
    raw_prob_human = predict(raw_eval_x, weights, bias)
    attacked_prob_human = predict(attacked_eval_x, weights, bias)

    raw_metrics = binary_metrics(eval_y, raw_prob_human)
    attacked_metrics = binary_metrics(eval_y, attacked_prob_human)
    machine_mask = eval_y == 0
    human_mask = eval_y == 1
    result = {
        "metric_scope": (
            "held-out prompt-fold proxy detector; output is probability of human "
            "authorship; not official hidden detector score"
        ),
        "train_rows": int(train_mask.sum()),
        "eval_rows": int(eval_mask.sum()),
        "raw_detector": raw_metrics,
        "attacked_detector": attacked_metrics,
        "evasion_view": {
            "auc_drop": float(raw_metrics["auc_human_positive"] - attacked_metrics["auc_human_positive"]),
            "one_minus_auc_before": float(1.0 - raw_metrics["auc_human_positive"]),
            "one_minus_auc_after": float(1.0 - attacked_metrics["auc_human_positive"]),
            "mean_prob_human_machine_before": float(raw_prob_human[machine_mask].mean()),
            "mean_prob_human_machine_after": float(attacked_prob_human[machine_mask].mean()),
            "mean_prob_human_human_before": float(raw_prob_human[human_mask].mean()),
            "mean_prob_human_human_after": float(attacked_prob_human[human_mask].mean()),
            "machine_as_human_rate_before": float((raw_prob_human[machine_mask] >= 0.5).mean()),
            "machine_as_human_rate_after": float((attacked_prob_human[machine_mask] >= 0.5).mean()),
        },
    }
    (run_dir / "proxy_detector_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "row_index": np.where(eval_mask)[0],
            "label": eval_y,
            "prob_human_raw": raw_prob_human,
            "prob_human_attacked": attacked_prob_human,
        }
    ).to_csv(run_dir / "proxy_detector_predictions.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
