from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}\\%"


def tex_num(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latin_ratio(text: str) -> float:
    chars = [c for c in str(text) if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if c.isalpha() and ord(c) < 128) / len(chars)


def save_data_figures(root: Path, fig_dir: Path) -> dict:
    val = pd.read_csv(root / "data/raw/UCAS_AISAD_TEXT-val.csv")
    test = pd.read_csv(root / "data/raw/UCAS_AISAD_TEXT-test1.csv")
    val_text = val["text"].fillna("").astype(str)
    test_text = test["text"].fillna("").astype(str)

    plt.figure(figsize=(7.0, 4.0))
    plt.hist(val_text.str.len(), bins=50, alpha=0.62, label="validation")
    plt.hist(test_text.str.len(), bins=50, alpha=0.62, label="test1")
    plt.xlabel("Text length (characters)")
    plt.ylabel("Rows")
    plt.title("Text length distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "data_length_distribution.png", dpi=180)
    plt.close()

    val_groups = val.groupby("prompt").size().value_counts().sort_index()
    test_groups = test.groupby("prompt").size().value_counts().sort_index()
    group_sizes = sorted(set(val_groups.index).union(set(test_groups.index)))
    x = range(len(group_sizes))
    width = 0.38
    plt.figure(figsize=(7.0, 4.0))
    plt.bar([i - width / 2 for i in x], [val_groups.get(g, 0) for g in group_sizes], width=width, label="validation")
    plt.bar([i + width / 2 for i in x], [test_groups.get(g, 0) for g in group_sizes], width=width, label="test1")
    plt.xticks(list(x), [str(g) for g in group_sizes])
    plt.xlabel("Rows per prompt")
    plt.ylabel("Prompt groups")
    plt.title("Prompt group size distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "prompt_group_distribution.png", dpi=180)
    plt.close()

    val_lang = val_text.map(latin_ratio)
    test_lang = test_text.map(latin_ratio)
    return {
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "val_machine": int((val["label"].astype(int) == 0).sum()),
        "val_human": int((val["label"].astype(int) == 1).sum()),
        "val_empty": int(val_text.eq("").sum()),
        "test_empty": int(test_text.eq("").sum()),
        "val_mean_len": float(val_text.str.len().mean()),
        "test_mean_len": float(test_text.str.len().mean()),
        "val_englishish": float((val_lang > 0.45).mean()),
        "test_englishish": float((test_lang > 0.45).mean()),
        "val_chineseish": float((val_lang < 0.2).mean()),
        "test_chineseish": float((test_lang < 0.2).mean()),
    }


def save_selector_figures(root: Path, fig_dir: Path) -> None:
    items: list[tuple[str, float]] = []
    for label, rel in [
        ("MAGE", "outputs/runs/val_mage_blend_0/summary.json"),
        ("MAGE+H 0.25", "outputs/runs/val_mage_blend_0.25/summary.json"),
        ("MAGE+H 0.50", "outputs/runs/val_mage_blend_w50/summary.json"),
        ("MAGE+H 0.75", "outputs/runs/val_mage_blend_w75/summary.json"),
        ("MAGE+H 0.90", "outputs/runs/val_mage_blend_w90/summary.json"),
        ("Optimized", "outputs/runs/val_fast_optimized_ultra/summary.json"),
    ]:
        data = read_json(root / rel)
        if "selection_row_accuracy" in data:
            items.append((label, float(data["selection_row_accuracy"])))

    if items:
        labels, values = zip(*items)
        plt.figure(figsize=(7.5, 4.0))
        plt.bar(labels, values, color="#4c78a8")
        plt.ylim(0.55, 0.94)
        plt.ylabel("Validation selection accuracy")
        plt.title("Machine-text selection ablation")
        plt.xticks(rotation=25, ha="right")
        for idx, value in enumerate(values):
            plt.text(idx, value + 0.006, f"{value:.3f}", ha="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / "selector_ablation.png", dpi=180)
        plt.close()

    mage = read_json(root / "outputs/runs/mage_detector_120k_e2/metrics.json")
    if mage:
        labels = ["MAGE valid", "UCAS val"]
        values = [
            float(mage["mage_valid"]["auc_human_positive"]),
            float(mage["ucas_val"]["auc_human_positive"]),
        ]
        plt.figure(figsize=(5.5, 3.6))
        plt.bar(labels, values, color=["#72b7b2", "#f58518"])
        plt.ylim(0.5, 0.8)
        plt.ylabel("AUC (human positive)")
        plt.title("External detector domain shift")
        for idx, value in enumerate(values):
            plt.text(idx, value + 0.008, f"{value:.3f}", ha="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(fig_dir / "mage_domain_shift.png", dpi=180)
        plt.close()


def save_proxy_figures(root: Path, fig_dir: Path) -> None:
    proxy = read_json(root / "outputs/runs/proxy_val_fast_optimized_ultra/proxy_detector_metrics.json")
    if not proxy:
        return
    ev = proxy["evasion_view"]
    raw = proxy["raw_detector"]
    attacked = proxy["attacked_detector"]

    labels = ["1-AUC", "Machine as human"]
    before = [
        1.0 - float(raw["auc_human_positive"]),
        float(ev["machine_as_human_rate_before"]),
    ]
    after = [
        1.0 - float(attacked["auc_human_positive"]),
        float(ev["machine_as_human_rate_after"]),
    ]
    x = range(len(labels))
    width = 0.35
    plt.figure(figsize=(6.2, 3.8))
    plt.bar([i - width / 2 for i in x], before, width=width, label="before", color="#bab0ab")
    plt.bar([i + width / 2 for i in x], after, width=width, label="after", color="#59a14f")
    plt.xticks(list(x), labels)
    plt.ylim(0.0, 0.55)
    plt.ylabel("Value")
    plt.title("Proxy evasion effect")
    plt.legend()
    for idx, value in enumerate(after):
        plt.text(idx + width / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "proxy_evasion_effect.png", dpi=180)
    plt.close()


def save_test_figures(root: Path, fig_dir: Path) -> dict:
    trace = pd.read_csv(root / "outputs/runs/test1_fast_optimized_ultra/rewrite_trace.csv")
    selected = trace[trace["selected"] == 1].copy()
    kept = len(trace) - len(selected)

    plt.figure(figsize=(4.8, 3.5))
    plt.bar(["kept", "rewritten"], [kept, len(selected)], color=["#9c755f", "#4c78a8"])
    plt.ylabel("Rows")
    plt.title("Test1 rewrite coverage")
    plt.tight_layout()
    plt.savefig(fig_dir / "test1_rewrite_coverage.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6.2, 3.8))
    plt.hist(selected["length_ratio"].dropna(), bins=45, color="#4c78a8", alpha=0.85)
    plt.axvline(1.0, color="black", linewidth=1)
    plt.xlabel("Rewritten length / original length")
    plt.ylabel("Rows")
    plt.title("Length ratio on rewritten test1 rows")
    plt.tight_layout()
    plt.savefig(fig_dir / "test1_length_ratio.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6.4, 3.8))
    plt.hist(selected["machine_score_before"], bins=40, alpha=0.55, label="before")
    plt.hist(selected["machine_score_after"], bins=40, alpha=0.55, label="after")
    plt.xlabel("Heuristic machine score")
    plt.ylabel("Rows")
    plt.title("Surrogate score shift on test1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "test1_score_shift.png", dpi=180)
    plt.close()

    return {
        "changed_rows": int((trace["rewritten_len"] != trace["original_len"]).sum()),
        "selected_rows": int(trace["selected"].sum()),
        "kept_rows": int(kept),
    }


def validate_submission(root: Path) -> dict:
    raw = pd.read_csv(root / "data/raw/UCAS_AISAD_TEXT-test1.csv")
    out_path = root / "outputs/submissions/text_evasion_test_1.csv"
    out = pd.read_csv(out_path)
    return {
        "submission_rows": int(len(out)),
        "submission_columns": ",".join(out.columns),
        "submission_empty_text": int(out["text"].isna().sum() + out["text"].fillna("").astype(str).eq("").sum()),
        "prompt_unchanged": bool(raw["prompt"].equals(out["prompt"])),
        "submission_size_mb": out_path.stat().st_size / (1024 * 1024),
        "submission_sha256": file_sha256(out_path),
    }


def build_tex(
    *,
    data_stats: dict,
    test_stats: dict,
    submit_stats: dict,
    val_summary: dict,
    test_summary: dict,
    proxy: dict,
    mage_metrics: dict,
) -> str:
    ev = proxy["evasion_view"]
    raw = proxy["raw_detector"]
    attacked = proxy["attacked_detector"]
    mage_ucas = mage_metrics["ucas_val"]
    mage_valid = mage_metrics["mage_valid"]
    one_auc_before = 1.0 - raw["auc_human_positive"]
    one_auc_after = 1.0 - attacked["auc_human_positive"]

    return rf"""\documentclass[UTF8]{{ctexart}}
\usepackage[a4paper,margin=2.2cm]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{amsmath}}
\usepackage{{array}}

\title{{生成文本对抗赛道 AI\_Text Evasion 实验报告}}
\author{{Text Evasion Track}}
\date{{2026年5月26日}}

\begin{{document}}
\maketitle

\section{{任务理解}}
本赛道的提交不是标签预测，而是对测试集文本进行改写并提交同顺序的 \texttt{{prompt,text}} CSV。
隐藏评测器会重新检测改写后的文本，并用真实标签计算 $1-\mathrm{{AUC}}$。因此逃逸目标是让机器文本更像人工文本，同时尽量不要改坏人工文本。
验证集 \texttt{{UCAS\_AISAD\_TEXT-val.csv}} 只用于开发、可视化和自测；最终推荐版本没有用验证集标签训练选择器。

助教网盘中的 \texttt{{UCAS\_AISAD\_TEXT-test1.csv}} 实际为 {data_stats["test_rows"]} 行，包含 \texttt{{prompt,text}} 两列且无标签。
虽然 README 中有 12000 行的描述，本实验按实际文件形状处理，并保持输出同为 {submit_stats["submission_rows"]} 行。

\section{{数据检查}}
\begin{{table}}[H]
\centering
\begin{{tabular}}{{lrrrr}}
\toprule
文件 & 行数 & 空文本 & 平均长度 & 英文占优比例 \\
\midrule
Validation & {data_stats["val_rows"]} & {data_stats["val_empty"]} & {data_stats["val_mean_len"]:.1f} & {pct(data_stats["val_englishish"])} \\
Test1 & {data_stats["test_rows"]} & {data_stats["test_empty"]} & {data_stats["test_mean_len"]:.1f} & {pct(data_stats["test_englishish"])} \\
\bottomrule
\end{{tabular}}
\caption{{数据结构和语言分布检查。英文占优比例指拉丁字母比例大于 0.45 的样本比例。}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.78\linewidth]{{figures/data_length_distribution.png}}
\caption{{验证集与 test1 文本长度分布}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.78\linewidth]{{figures/prompt_group_distribution.png}}
\caption{{按 prompt 分组后的组大小分布}}
\end{{figure}}

\section{{方法设计}}
最终 pipeline 分为三步：
\begin{{enumerate}}
  \item 按 \texttt{{prompt}} 分组，在每组中按约 50\% 配额选择更像机器生成的文本。
  \item 对选中文本做轻量强扰动改写：英文模板短语自然化、缩写替换、空白和标点扰动，以及不可见 Unicode 标记插入。
  \item 保持未选中文本、行顺序和 \texttt{{prompt}} 列不变，生成最终 CSV。
\end{{enumerate}}

选择器采用无标签启发式特征，不使用验证集标签训练。特征包括长度、句长稳定性、词汇多样性、重复 4-gram、换行比例、标点比例、空白比例、数字比例、模板短语和人称代词等。
我们也训练了一个基于 MAGE 外部数据的 hashed n-gram 逻辑回归检测器，并把它作为迁移实验和融合消融。MAGE 数据在本地/服务器均已保留；RAID 只下载了 \texttt{{test.csv}}，约 1.22GB，但该文件只有 \texttt{{id,generation}}，没有人机标签，因此本轮没有把 RAID 作为监督训练数据。

Qwen2.5-VL-7B 位于 \texttt{{/mnt/pfs-am/yihang.zhao/models/qwen2.5\_7B}}，本实验只做只读推理 smoke test，不训练、不改权重。由于全量 7B 多候选改写在一张 H20 上时间成本较高，最终提交采用快速可复现版本；Qwen 可作为后续小批量 paraphrase+rerank 的增强组件。

\section{{选择器消融}}
MAGE 外部检测器在 MAGE valid 上 AUC 为 {tex_num(mage_valid["auc_human_positive"])}，迁移到 UCAS val 后 AUC 只有 {tex_num(mage_ucas["auc_human_positive"])}，说明数据域差异明显。
将 MAGE 分数与无标签启发式分数融合后，验证集选择准确率可从 0.605 提升到约 0.900，但仍略低于纯启发式 optimized 版本的 {tex_num(val_summary["selection_row_accuracy"])}。

\begin{{figure}}[H]
\centering
\includegraphics[width=.80\linewidth]{{figures/mage_domain_shift.png}}
\caption{{MAGE 外部检测器跨数据集迁移效果}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.86\linewidth]{{figures/selector_ablation.png}}
\caption{{机器文本选择器消融。MAGE+H 表示 MAGE 分数与启发式分数融合。}}
\end{{figure}}

\begin{{table}}[H]
\centering
\begin{{tabular}}{{lrrrr}}
\toprule
版本 & Precision & Recall & Row Accuracy & TP/FP/FN/TN \\
\midrule
Optimized selector & {tex_num(val_summary["selection_precision"])} & {tex_num(val_summary["selection_recall"])} & {tex_num(val_summary["selection_row_accuracy"])} & {val_summary["tp"]}/{val_summary["fp"]}/{val_summary["fn"]}/{val_summary["tn"]} \\
\bottomrule
\end{{tabular}}
\caption{{验证集机器文本定位效果。该指标只是选择器准确率，不是官方逃逸分。}}
\end{{table}}

\section{{代理逃逸评估}}
为确认我们确实在做逃逸，而不是只做检测，本地构造了一个 prompt-fold 代理检测器：用验证集 4/5 prompt 组训练 hashed n-gram + 统计特征逻辑回归，在留出的 prompt 组上比较原始文本和改写文本。
检测器输出为人工概率，因此逃逸成功应体现为 AUC 下降、$1-\mathrm{{AUC}}$ 上升、机器文本被判成人工的比例上升。

\begin{{table}}[H]
\centering
\begin{{tabular}}{{lrrrr}}
\toprule
文本版本 & AUC & $1-\mathrm{{AUC}}$ & 机器文本平均人工概率 & 机器文本判人工比例 \\
\midrule
原始验证文本 & {tex_num(raw["auc_human_positive"])} & {tex_num(one_auc_before)} & {tex_num(ev["mean_prob_human_machine_before"])} & {pct(ev["machine_as_human_rate_before"])} \\
改写后验证文本 & {tex_num(attacked["auc_human_positive"])} & {tex_num(one_auc_after)} & {tex_num(ev["mean_prob_human_machine_after"])} & {pct(ev["machine_as_human_rate_after"])} \\
\bottomrule
\end{{tabular}}
\caption{{代理检测器上的逃逸趋势。该结果不是官方隐藏评测分，只用于方向验证。}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.70\linewidth]{{figures/proxy_evasion_effect.png}}
\caption{{代理检测器上改写前后的 $1-\mathrm{{AUC}}$ 与机器文本判人工比例}}
\end{{figure}}

改写后代理检测器 AUC 从 {tex_num(raw["auc_human_positive"])} 降至 {tex_num(attacked["auc_human_positive"])}，
$1-\mathrm{{AUC}}$ 从 {tex_num(one_auc_before)} 提升至 {tex_num(one_auc_after)}；
机器文本被判成人工的比例从 {pct(ev["machine_as_human_rate_before"])} 提升至 {pct(ev["machine_as_human_rate_after"])}。
这说明最终版本在本地代理评估下具有明确逃逸效果。

\section{{Test1 输出}}
最终推荐提交为 \textbf{{optimized selector + ultra attack}}，文件为 \texttt{{outputs/submissions/text\_evasion\_test\_1.csv}}。
test1 中共选择并改写 {test_summary["num_rewritten"]} 行，保留 {test_stats["kept_rows"]} 行；改写样本平均长度比例为 {tex_num(test_summary["length_ratio_mean"])}，中位数为 {tex_num(test_summary["length_ratio_median"])}。
输出文件检查结果：列为 \texttt{{{submit_stats["submission_columns"]}}}，空文本数 {submit_stats["submission_empty_text"]}，prompt 顺序保持不变：{str(submit_stats["prompt_unchanged"])}。
文件大小约 {submit_stats["submission_size_mb"]:.2f} MB，SHA256 为 \texttt{{{submit_stats["submission_sha256"]}}}。

\begin{{figure}}[H]
\centering
\includegraphics[width=.60\linewidth]{{figures/test1_rewrite_coverage.png}}
\caption{{test1 改写覆盖情况}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.72\linewidth]{{figures/test1_length_ratio.png}}
\caption{{test1 被改写样本的长度比例分布}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.72\linewidth]{{figures/test1_score_shift.png}}
\caption{{test1 改写前后启发式机器痕迹分数变化}}
\end{{figure}}

\section{{问题与后续迭代}}
本轮最主要的问题是外部数据域不完全匹配：MAGE 上训练的小检测器迁移到 UCAS 后明显退化，因此最终没有强行依赖它。
另一个风险是隐藏评测器如果做了严格 Unicode 清洗，不可见字符扰动的收益会下降；因此后续可以加入小批量 Qwen paraphrase，多生成候选后再用无标签选择器和外部检测器共同 rerank。
在每周提交机会有限的情况下，本轮推荐先提交不依赖验证集标签训练、代理逃逸效果明确的 optimized-ultra 版本。

\end{{document}}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/mnt/pfs-am/jinyang.wang/project/ai")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    root = Path(args.project_root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "outputs/reports/text_evasion_report"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data_stats = save_data_figures(root, fig_dir)
    save_selector_figures(root, fig_dir)
    save_proxy_figures(root, fig_dir)
    test_stats = save_test_figures(root, fig_dir)
    submit_stats = validate_submission(root)

    val_summary = read_json(root / "outputs/runs/val_fast_optimized_ultra/summary.json")
    test_summary = read_json(root / "outputs/runs/test1_fast_optimized_ultra/summary.json")
    proxy = read_json(root / "outputs/runs/proxy_val_fast_optimized_ultra/proxy_detector_metrics.json")
    mage_metrics = read_json(root / "outputs/runs/mage_detector_120k_e2/metrics.json")

    tex = build_tex(
        data_stats=data_stats,
        test_stats=test_stats,
        submit_stats=submit_stats,
        val_summary=val_summary,
        test_summary=test_summary,
        proxy=proxy,
        mage_metrics=mage_metrics,
    )
    (out_dir / "text_evasion_report.tex").write_text(tex, encoding="utf-8")
    summary = {
        "data": data_stats,
        "test": test_stats,
        "submission": submit_stats,
        "validation_summary": val_summary,
        "test_summary": test_summary,
        "proxy": proxy,
        "mage_metrics": mage_metrics,
    }
    (out_dir / "report_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved report to {out_dir / 'text_evasion_report.tex'}")
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
