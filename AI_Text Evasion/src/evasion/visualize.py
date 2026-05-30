from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_basic_plots(run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    trace_path = run_dir / "rewrite_trace.csv"
    if not trace_path.exists():
        return
    trace = pd.read_csv(trace_path)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "selected" in trace:
        counts = trace["selected"].value_counts().sort_index()
        plt.figure(figsize=(5, 3.2))
        plt.bar(["kept", "rewritten"], [counts.get(0, 0), counts.get(1, 0)])
        plt.ylabel("Rows")
        plt.title("Rewrite coverage")
        plt.tight_layout()
        plt.savefig(fig_dir / "rewrite_coverage.png", dpi=180)
        plt.close()

    if "length_ratio" in trace:
        values = trace.loc[trace["selected"] == 1, "length_ratio"].dropna()
        if len(values):
            plt.figure(figsize=(5.5, 3.2))
            plt.hist(values, bins=40, color="#3b75af", alpha=0.85)
            plt.axvline(1.0, color="black", linewidth=1)
            plt.xlabel("Rewritten length / original length")
            plt.ylabel("Rows")
            plt.title("Length preservation")
            plt.tight_layout()
            plt.savefig(fig_dir / "length_ratio.png", dpi=180)
            plt.close()

    if {"machine_score_before", "machine_score_after"}.issubset(trace.columns):
        selected = trace[trace["selected"] == 1]
        if len(selected):
            plt.figure(figsize=(5.5, 3.2))
            plt.hist(
                selected["machine_score_before"],
                bins=35,
                alpha=0.55,
                label="before",
            )
            plt.hist(
                selected["machine_score_after"],
                bins=35,
                alpha=0.55,
                label="after",
            )
            plt.xlabel("Heuristic machine score")
            plt.ylabel("Rows")
            plt.title("Surrogate score shift")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_dir / "score_shift.png", dpi=180)
            plt.close()

    summary_path = run_dir / "summary.json"
    summary = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
    summary.update({
        "num_rows": int(len(trace)),
        "num_rewritten": int(trace["selected"].sum()) if "selected" in trace else 0,
    })
    if "length_ratio" in trace:
        values = trace.loc[trace["selected"] == 1, "length_ratio"].dropna()
        if len(values):
            summary.update({
                "length_ratio_mean": float(values.mean()),
                "length_ratio_median": float(values.median()),
            })
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
