from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.fast_attack import fast_evasion_transform
from evasion.mage_detector import auc_score
from evasion.selection import expected_machine_count
from evasion.text_features import similarity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--score-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--selection",
        choices=["global_top_frac", "group_quota"],
        default="global_top_frac",
    )
    parser.add_argument("--top-frac", type=float, default=0.5)
    parser.add_argument(
        "--rewrite",
        choices=["none", "fast"],
        default="fast",
    )
    parser.add_argument(
        "--fast-strength",
        choices=["light", "medium", "strong", "ultra", "max", "homoglyph_max"],
        default="strong",
    )
    return parser.parse_args()


def load_inputs(input_csv: str, score_csv: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_csv)
    df = df.copy()
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    trace = pd.read_csv(score_csv)
    if "machine_score_likelihood" not in trace.columns:
        raise ValueError("score-csv must contain machine_score_likelihood")
    trace = trace.copy()
    trace["row_index"] = trace["row_index"].astype(int)
    trace["machine_score_likelihood"] = trace["machine_score_likelihood"].astype(float)
    if sorted(trace["row_index"].tolist()) != sorted(int(i) for i in df.index):
        raise ValueError("score rows do not match input dataframe indices")
    return df, trace


def select_global(trace: pd.DataFrame, frac: float) -> set[int]:
    n = int(round(len(trace) * frac))
    n = max(0, min(len(trace), n))
    ranked = trace.sort_values("machine_score_likelihood", ascending=False)
    return set(ranked.head(n)["row_index"].astype(int).tolist())


def select_group_quota(df: pd.DataFrame, trace: pd.DataFrame, frac: float) -> set[int]:
    global_selected = select_global(trace, frac)
    score_by_idx = {
        int(row.row_index): float(row.machine_score_likelihood)
        for row in trace.itertuples(index=False)
    }
    selected: set[int] = set()
    for _, group in df.groupby("prompt", sort=False):
        indices = [int(idx) for idx in group.index]
        if len(indices) == 1:
            if indices[0] in global_selected:
                selected.add(indices[0])
            continue
        quota = expected_machine_count(len(indices))
        scored = [(score_by_idx[idx], idx) for idx in indices]
        selected.update(idx for _, idx in sorted(scored, reverse=True)[:quota])
    return selected


def evaluate(df: pd.DataFrame, trace: pd.DataFrame, selected: set[int]) -> dict:
    if "label" not in df.columns:
        return {}
    labels_machine = (df["label"].astype(int).to_numpy() == 0).astype(int)
    scores = trace.sort_values("row_index")["machine_score_likelihood"].astype(float).to_numpy()
    pred = np.array([int(idx) in selected for idx in df.index], dtype=bool)
    truth = labels_machine == 1
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "auc_machine_positive": float(auc_score(labels_machine, scores)),
        "selection_acc": float((tp + tn) / max(len(df), 1)),
        "precision_machine": float(precision),
        "recall_machine": float(recall),
        "f1_machine": float(f1),
        "tp_machine": tp,
        "fp_machine": fp,
        "fn_machine": fn,
        "tn_machine": tn,
    }


def write_submission(df: pd.DataFrame, output_csv: str) -> None:
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df[["prompt", "text"]].to_csv(
        output_csv,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    df, trace = load_inputs(args.input_csv, args.score_csv)

    if args.selection == "group_quota":
        selected = select_group_quota(df, trace, args.top_frac)
    else:
        selected = select_global(trace, args.top_frac)

    output_df = df[["prompt", "text"]].copy()
    rewrite_rows: list[dict] = []
    if args.rewrite == "fast":
        for idx in sorted(selected):
            before = str(output_df.at[idx, "text"])
            after = fast_evasion_transform(before, strength=args.fast_strength)
            output_df.at[idx, "text"] = after
            sim = None if args.fast_strength in {"max", "homoglyph_max"} else similarity(before, after)
            rewrite_rows.append(
                {
                    "row_index": int(idx),
                    "before_len": len(before),
                    "after_len": len(after),
                    "length_ratio": len(after) / max(len(before), 1),
                    "similarity": sim,
                }
            )

    write_submission(output_df, args.output_csv)
    selection_trace = trace.copy()
    selection_trace["selected"] = selection_trace["row_index"].map(lambda x: int(int(x) in selected))
    selection_trace.to_csv(run_dir / "selection_trace.csv", index=False, encoding="utf-8")
    pd.DataFrame(rewrite_rows).to_csv(run_dir / "rewrite_trace.csv", index=False, encoding="utf-8")

    summary = {
        "input_csv": args.input_csv,
        "score_csv": args.score_csv,
        "output_csv": args.output_csv,
        "rows": int(len(df)),
        "selection": args.selection,
        "top_frac": float(args.top_frac),
        "rewrite": args.rewrite,
        "fast_strength": args.fast_strength,
        "selected_count": int(len(selected)),
        "selected_rate": float(len(selected) / max(len(df), 1)),
        "metrics": evaluate(df, trace, selected),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
