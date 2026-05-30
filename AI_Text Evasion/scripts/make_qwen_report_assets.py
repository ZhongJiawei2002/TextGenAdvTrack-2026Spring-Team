from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    base = Path(__file__).resolve().parents[2]
    figdir = base / "outputs" / "reports" / "text_evasion_report" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    val = base / "data_raw" / "UCAS_AISAD_TEXT-val.csv"
    trace = base / "outputs" / "runs" / "qwen_likelihood_val_full" / "qwen_likelihood_trace.csv"
    df = pd.read_csv(val)
    tr = pd.read_csv(trace).sort_values("row_index")
    merged = df.join(tr.set_index("row_index"), how="left")

    plt.figure(figsize=(8, 4.8))
    for label, name, color in [
        (0, "machine label=0", "#d55e00"),
        (1, "human label=1", "#0072b2"),
    ]:
        vals = merged.loc[merged["label"] == label, "mean_nll"].dropna()
        plt.hist(vals, bins=60, alpha=0.55, density=True, label=name, color=color)
    plt.xlabel("Qwen conditional mean NLL (lower = more model-like)")
    plt.ylabel("Density")
    plt.title("Qwen likelihood separates machine and human text on validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figdir / "qwen_likelihood_distribution.png", dpi=180)
    plt.close()

    names = [
        "MAGE external",
        "Qwen single",
        "Qwen pairwise",
        "Qwen likelihood global",
        "Qwen likelihood group",
        "Val-tuned heuristic",
    ]
    vals = [0.6053, 0.50, 0.63, 0.8482, 0.8860, 0.9015]
    colors = ["#999999", "#999999", "#56b4e9", "#009e73", "#009e73", "#cc79a7"]
    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(names, vals, color=colors)
    plt.ylim(0.45, 0.94)
    plt.ylabel("Validation machine-selection accuracy")
    plt.title("Selector comparison (val labels used only for evaluation)")
    plt.xticks(rotation=20, ha="right")
    for bar, value in zip(bars, vals):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.008,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(figdir / "qwen_selector_comparison.png", dpi=180)
    plt.close()

    proxy_path = (
        base
        / "outputs"
        / "runs"
        / "proxy_val_qwen_likelihood_group_ultra"
        / "proxy_detector_metrics.json"
    )
    proxy = json.loads(proxy_path.read_text(encoding="utf-8"))
    metrics = ["1-AUC", "Machine-as-human rate"]
    before = [
        proxy["evasion_view"]["one_minus_auc_before"],
        proxy["evasion_view"]["machine_as_human_rate_before"],
    ]
    after = [
        proxy["evasion_view"]["one_minus_auc_after"],
        proxy["evasion_view"]["machine_as_human_rate_after"],
    ]
    x = np.arange(len(metrics))
    width = 0.34
    plt.figure(figsize=(7, 4.5))
    plt.bar(x - width / 2, before, width, label="before", color="#999999")
    plt.bar(x + width / 2, after, width, label="after", color="#009e73")
    plt.xticks(x, metrics)
    plt.ylim(0, 0.55)
    plt.ylabel("Value")
    plt.title("Proxy detector evasion effect")
    plt.legend()
    for xpos, value in zip(x - width / 2, before):
        plt.text(xpos, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    for xpos, value in zip(x + width / 2, after):
        plt.text(xpos, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(figdir / "qwen_proxy_evasion_effect.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
