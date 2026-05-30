from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.fast_attack import fast_evasion_transform
from evasion.mage_detector import MageDetector, standardize_scores
from evasion.selection import expected_machine_count
from evasion.supervised_selector import fit_linear_selector
from evasion.text_features import (
    feature_dict,
    optimized_machine_score,
    robust_feature_stats,
    safe_len,
    similarity,
)
from evasion.visualize import save_basic_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--strength", choices=["light", "medium", "strong", "ultra"], default="medium")
    parser.add_argument(
        "--selector",
        choices=["optimized", "supervised", "mage"],
        default="optimized",
    )
    parser.add_argument("--selector-val-csv")
    parser.add_argument("--supervised-l2", type=float, default=0.01)
    parser.add_argument("--detector-model")
    parser.add_argument(
        "--mage-heuristic-weight",
        type=float,
        default=0.0,
        help="Blend MAGE machine score with the unsupervised optimized score.",
    )
    parser.add_argument("--quota-frac", type=float, default=0.5)
    parser.add_argument("--include-singletons", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def group_quota(group_size: int, quota_frac: float, include_singletons: bool) -> int:
    if group_size <= 1:
        return 1 if include_singletons else 0
    default_quota = expected_machine_count(group_size)
    if quota_frac <= 0:
        return default_quota
    quota = int(round(group_size * quota_frac))
    quota = max(1, min(group_size, quota))
    # Keep odd groups slightly machine-heavy, matching validation behavior.
    if group_size % 2 == 1 and quota_frac == 0.5:
        quota = default_quota
    return quota


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_csv)
    if args.limit:
        df = df.iloc[: args.limit].copy()
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    features = [feature_dict(text) for text in tqdm(df["text"], desc="features")]
    stats = robust_feature_stats(features)
    attack_scores = [optimized_machine_score(row, stats) for row in features]
    selector_payload: dict | None = None
    if args.selector == "supervised":
        if not args.selector_val_csv:
            raise ValueError("--selector-val-csv is required when --selector=supervised")
        val_df = pd.read_csv(args.selector_val_csv)
        val_df["prompt"] = val_df["prompt"].fillna("").astype(str)
        val_df["text"] = val_df["text"].fillna("").astype(str)
        selector = fit_linear_selector(val_df, l2=args.supervised_l2)
        scores = selector.scores(df)
        selector_payload = {
            "selector": "supervised",
            "l2": selector.l2,
            "feature_keys": selector.feature_keys,
            "medians": selector.medians,
            "iqrs": selector.iqrs,
            "weights": selector.weights,
        }
    elif args.selector == "mage":
        if not args.detector_model:
            raise ValueError("--detector-model is required when --selector=mage")
        detector = MageDetector.load(args.detector_model)
        probs_human = detector.prob_human(df["text"].tolist())
        mage_machine_scores = 1.0 - probs_human
        if args.mage_heuristic_weight > 0:
            weight = max(0.0, min(float(args.mage_heuristic_weight), 1.0))
            scores = (
                (1.0 - weight) * standardize_scores(mage_machine_scores)
                + weight * standardize_scores(attack_scores)
            )
        else:
            scores = mage_machine_scores
        selector_payload = {
            "selector": "mage",
            "detector_model": str(Path(args.detector_model)),
            "detector_metadata": detector.metadata,
            "mage_heuristic_weight": float(args.mage_heuristic_weight),
        }
    else:
        scores = attack_scores

    selected: set[int] = set()
    selection_rows = []
    for prompt, group in df.groupby("prompt", sort=False):
        indices = list(group.index)
        quota = group_quota(len(indices), args.quota_frac, args.include_singletons)
        ranked = sorted(((scores[idx], idx) for idx in indices), reverse=True)
        picked = {idx for _, idx in ranked[:quota]}
        selected.update(int(idx) for idx in picked)
        for score, idx in ranked:
            selection_rows.append(
                {
                    "row_index": int(idx),
                    "prompt": prompt,
                    "group_size": len(indices),
                    "quota": quota,
                    "selection_score": float(score),
                    "optimized_machine_score": float(attack_scores[idx]),
                    "selected": int(idx in picked),
                }
            )

    out = df[["prompt", "text"]].copy()
    trace_rows = []
    for idx in tqdm(df.index, desc="fast attack"):
        original = str(df.at[idx, "text"])
        rewritten = original
        if int(idx) in selected:
            rewritten = fast_evasion_transform(original, strength=args.strength)
            out.at[idx, "text"] = rewritten
        trace_rows.append(
            {
                "row_index": int(idx),
                "selected": int(int(idx) in selected),
                "original_len": safe_len(original),
                "rewritten_len": safe_len(rewritten),
                "length_ratio": safe_len(rewritten) / max(safe_len(original), 1),
                "similarity": similarity(original, rewritten),
                "selection_score": float(scores[idx]),
                "machine_score_before": float(attack_scores[idx]),
                "machine_score_after": optimized_machine_score(
                    feature_dict(rewritten),
                    stats,
                ),
            }
        )

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out[["prompt", "text"]].to_csv(
        args.output_csv,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )
    pd.DataFrame(selection_rows).sort_values("row_index").to_csv(
        run_dir / "selection_trace.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(trace_rows).to_csv(
        run_dir / "rewrite_trace.csv",
        index=False,
        encoding="utf-8",
    )
    summary = {
        "num_rows": int(len(df)),
        "num_rewritten": int(len(selected)),
        "strength": args.strength,
        "selector": args.selector,
        "quota_frac": args.quota_frac,
        "include_singletons": bool(args.include_singletons),
    }
    if "label" in df.columns:
        true_machine = set(df.index[df["label"].astype(int) == 0])
        tp = len(selected & true_machine)
        summary.update(
            {
                "selection_precision": tp / max(len(selected), 1),
                "selection_recall": tp / max(len(true_machine), 1),
                "selection_row_accuracy": sum(
                    ((idx in selected) == (idx in true_machine)) for idx in df.index
                )
                / len(df),
                "tp": tp,
                "fp": len(selected - true_machine),
                "fn": len(true_machine - selected),
                "tn": len(set(df.index) - selected - true_machine),
            }
        )
    if selector_payload is not None:
        (run_dir / "selector_model.json").write_text(
            json.dumps(selector_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_basic_plots(run_dir)
    print(f"Saved submission to {args.output_csv}")
    print(f"Saved run artifacts to {run_dir}")


if __name__ == "__main__":
    main()
