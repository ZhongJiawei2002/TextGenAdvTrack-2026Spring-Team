from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .qwen_text import QwenTextRunner
from .text_features import heuristic_machine_score


@dataclass
class SelectionResult:
    row_indices: set[int]
    decisions: list[dict]


def expected_machine_count(group_size: int) -> int:
    if group_size <= 1:
        return 0
    if group_size % 2 == 0:
        return group_size // 2
    return group_size - group_size // 2


def select_with_oracle(df: pd.DataFrame) -> SelectionResult:
    if "label" not in df.columns:
        raise ValueError("oracle selection requires a label column")
    selected = set(df.index[df["label"].astype(int) == 0].tolist())
    decisions = [
        {
            "row_index": int(idx),
            "prompt": df.at[idx, "prompt"],
            "selection": "oracle",
            "selected": int(idx in selected),
        }
        for idx in df.index
    ]
    return SelectionResult(row_indices=selected, decisions=decisions)


def select_pairwise_heuristic(df: pd.DataFrame) -> SelectionResult:
    selected: set[int] = set()
    decisions: list[dict] = []
    for prompt, group in df.groupby("prompt", sort=False):
        indices = list(group.index)
        quota = expected_machine_count(len(indices))
        scored = [
            (heuristic_machine_score(df.at[idx, "text"]), idx)
            for idx in indices
        ]
        picked = {idx for _, idx in sorted(scored, reverse=True)[:quota]}
        selected.update(int(idx) for idx in picked)
        for score, idx in scored:
            decisions.append(
                {
                    "row_index": int(idx),
                    "prompt": prompt,
                    "selection": "group_heuristic",
                    "group_size": len(indices),
                    "quota": quota,
                    "score": float(score),
                    "selected": int(idx in picked),
                }
            )
    return SelectionResult(row_indices=selected, decisions=decisions)


def select_pairwise_qwen(df: pd.DataFrame, runner: QwenTextRunner) -> SelectionResult:
    fallback = select_pairwise_heuristic(df)
    fallback_by_prompt = {}
    for decision in fallback.decisions:
        if decision.get("selected"):
            fallback_by_prompt[decision["prompt"]] = decision["row_index"]

    selected: set[int] = set()
    decisions: list[dict] = []
    for prompt, group in df.groupby("prompt", sort=False):
        indices = list(group.index)
        if len(indices) == 2:
            pick = runner.judge_machine_index(
                prompt=str(prompt),
                text_a=str(df.at[indices[0], "text"]),
                text_b=str(df.at[indices[1], "text"]),
            )
            if pick is None:
                winner = fallback_by_prompt.get(prompt, indices[0])
                source = "qwen_pair_fallback"
            else:
                winner = indices[pick]
                source = "qwen_pair"
            selected.add(int(winner))
            for pos, idx in enumerate(indices):
                decisions.append(
                    {
                        "row_index": int(idx),
                        "prompt": prompt,
                        "selection": source,
                        "selected": int(idx == winner),
                    }
                )
        else:
            quota = expected_machine_count(len(indices))
            scored = [
                (heuristic_machine_score(df.at[idx, "text"]), idx)
                for idx in indices
            ]
            picked = {idx for _, idx in sorted(scored, reverse=True)[:quota]}
            selected.update(int(idx) for idx in picked)
            for score, idx in scored:
                decisions.append(
                    {
                        "row_index": int(idx),
                        "prompt": prompt,
                        "selection": "group_heuristic",
                        "group_size": len(indices),
                        "quota": quota,
                        "score": float(score),
                        "selected": int(idx in picked),
                    }
                )
    return SelectionResult(row_indices=selected, decisions=decisions)
