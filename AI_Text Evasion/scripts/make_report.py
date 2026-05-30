from __future__ import annotations

import argparse
import json
from pathlib import Path


TEMPLATE = r"""
\documentclass[UTF8]{ctexart}
\usepackage[a4paper,margin=2.3cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{amsmath}
\usepackage{float}

\title{生成文本对抗赛道逃逸方法实验报告}
\author{Team}
\date{\today}

\begin{document}
\maketitle

\section{任务理解}
本赛道要求在不改变样本顺序和字段名的前提下，仅改写机器生成文本，
尽量保持人工文本不变。评分指标为隐藏检测器上的 $1-\mathrm{AUC}$，
因此方法重点是降低机器文本被检测出的概率，同时避免误改人工文本。

\section{方法概述}
我们采用 Detector-Guided Paraphrase and Select 的轻量变体。测试集中同一
prompt 通常对应一条机器文本和一条人工文本，因此首先进行同 prompt 成对
比较，选择更可能为机器生成的答案；随后使用本地已有的 Qwen2.5-VL-7B
以纯文本模式生成多个改写候选；最后根据长度保持、字符相似度和启发式机器
痕迹分数选择候选。整个流程不微调、不修改共享 Qwen 权重。

\section{实验设置}
所有代码、缓存、输出和报告均放置在
\texttt{/mnt/pfs-am/jinyang.wang/project/ai} 下。Qwen 模型仅从
\texttt{/mnt/pfs-am/yihang.zhao/models/qwen2.5\_7B} 只读加载。

\section{可视化结果}
图~\ref{fig:coverage} 展示被改写样本比例；图~\ref{fig:length} 展示改写前后
长度保持情况；图~\ref{fig:score} 展示启发式机器痕迹分数变化。

\begin{figure}[H]
\centering
\includegraphics[width=.65\linewidth]{figures/rewrite_coverage.png}
\caption{改写覆盖率}
\label{fig:coverage}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=.65\linewidth]{figures/length_ratio.png}
\caption{改写长度比例分布}
\label{fig:length}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=.65\linewidth]{figures/score_shift.png}
\caption{改写前后启发式机器痕迹分数}
\label{fig:score}
\end{figure}

\section{运行摘要}
\begin{itemize}
  \item 样本数：NUM_ROWS
  \item 改写样本数：NUM_REWRITTEN
  \item 平均长度比例：LENGTH_RATIO_MEAN
  \item 中位长度比例：LENGTH_RATIO_MEDIAN
\end{itemize}

\section{问题与迭代}
初版方法避免训练大模型，优先保证端到端闭环。后续可在验证集上比较
oracle 选择、Qwen 成对选择和启发式选择，并根据隐藏评测反馈调整改写强度、
候选数和质量过滤阈值。

\end{document}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    summary_path = run_dir / "summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    text = TEMPLATE
    replacements = {
        "NUM_ROWS": str(summary.get("num_rows", "待补充")),
        "NUM_REWRITTEN": str(summary.get("num_rewritten", "待补充")),
        "LENGTH_RATIO_MEAN": f"{summary.get('length_ratio_mean', '待补充')}",
        "LENGTH_RATIO_MEDIAN": f"{summary.get('length_ratio_median', '待补充')}",
    }
    for key, value in replacements.items():
        text = text.replace(key, value)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Saved report source to {out}")


if __name__ == "__main__":
    main()
