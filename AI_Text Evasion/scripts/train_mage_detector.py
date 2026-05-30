from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.mage_detector import (  # noqa: E402
    MageDetector,
    STAT_KEYS,
    binary_metrics,
    normalized_items,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--valid-csv", required=True)
    parser.add_argument("--ucas-val-csv")
    parser.add_argument("--model-out", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--hash-dim", type=int, default=262144)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.18)
    parser.add_argument("--l2", type=float, default=2e-6)
    parser.add_argument("--max-train-rows", type=int, default=180000)
    parser.add_argument("--seed", type=int, default=20260526)
    return parser.parse_args()


def load_training_frame(path: str | Path, max_rows: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["text", "label"])
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    if max_rows and len(df) > max_rows:
        per_class = max_rows // 2
        parts = []
        for label in (0, 1):
            part = df[df["label"] == label]
            n = min(per_class, len(part))
            parts.append(part.sample(n=n, random_state=seed + label))
        df = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def train_detector(df: pd.DataFrame, args: argparse.Namespace) -> MageDetector:
    total_dim = args.hash_dim + len(STAT_KEYS)
    weights = np.zeros(total_dim, dtype=np.float32)
    bias = 0.0
    rng = random.Random(args.seed)
    indices = list(range(len(df)))
    labels = df["label"].to_numpy(dtype=np.float32)
    texts = df["text"].tolist()

    for epoch in range(args.epochs):
        rng.shuffle(indices)
        step_lr = args.lr / ((epoch + 1) ** 0.5)
        pbar = tqdm(indices, desc=f"train epoch {epoch + 1}/{args.epochs}")
        for idx in pbar:
            cols, vals = normalized_items(texts[idx], args.hash_dim)
            logit = float(weights[cols] @ vals + bias)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))
            err = prob - float(labels[idx])
            # Sparse L2 approximation: enough for this hashed online model.
            weights[cols] *= 1.0 - step_lr * args.l2
            weights[cols] -= step_lr * err * vals
            bias -= step_lr * err
    metadata = {
        "source": "MAGE",
        "train_rows_used": int(len(df)),
        "hash_dim": int(args.hash_dim),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "l2": float(args.l2),
        "seed": int(args.seed),
        "label_meaning": "label=1 human, label=0 machine",
    }
    return MageDetector(weights=weights, bias=float(bias), hash_dim=args.hash_dim, metadata=metadata)


def evaluate_file(
    detector: MageDetector,
    csv_path: str | Path,
    *,
    output_predictions: Path,
    max_rows: int = 0,
) -> dict:
    df = pd.read_csv(csv_path)
    if max_rows:
        df = df.iloc[:max_rows].copy()
    if "label" not in df.columns:
        raise ValueError(f"{csv_path} must contain label for evaluation")
    texts = df["text"].fillna("").astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()
    probs = detector.prob_human(texts)
    metrics = binary_metrics(labels, probs)
    out = pd.DataFrame(
        {
            "row_index": np.arange(len(df)),
            "label": labels,
            "prob_human": probs,
        }
    )
    if "prompt" in df.columns:
        out.insert(1, "prompt", df["prompt"].astype(str).values)
    output_predictions.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_predictions, index=False, encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    train_df = load_training_frame(args.train_csv, args.max_train_rows, args.seed)
    detector = train_detector(train_df, args)
    detector.save(args.model_out)

    metrics = {
        "train_rows_used": int(len(train_df)),
        "elapsed_sec": float(time.time() - start),
        "mage_valid": evaluate_file(
            detector,
            args.valid_csv,
            output_predictions=run_dir / "mage_valid_predictions.csv",
        ),
    }
    if args.ucas_val_csv:
        metrics["ucas_val"] = evaluate_file(
            detector,
            args.ucas_val_csv,
            output_predictions=run_dir / "ucas_val_predictions.csv",
        )

    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
