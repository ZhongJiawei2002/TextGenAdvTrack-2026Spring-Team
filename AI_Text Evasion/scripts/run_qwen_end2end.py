from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.fast_attack import fast_evasion_transform
from evasion.mage_detector import MageDetector, auc_score, standardize_scores
from evasion.qwen_text import GenerationConfig, QwenTextRunner
from evasion.selection import expected_machine_count
from evasion.text_features import clean_generation, quality_penalty, similarity


SYSTEM_CLASSIFY = (
    "You are a text forensics classifier. Given a task prompt and an answer, "
    "decide whether the answer is more likely MACHINE-generated or HUMAN-written. "
    "Use broad evidence such as generic phrasing, unnatural formatting, repetition, "
    "over-polished structure, and encoding artifacts, but do not rely on length alone. "
    "Return exactly one token in this format: MACHINE:<0-100> or HUMAN:<0-100>."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--model-path",
        default="/mnt/pfs-am/yihang.zhao/models/qwen2.5_7B",
    )
    parser.add_argument("--mage-model", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=2400)
    parser.add_argument(
        "--selection",
        choices=["qwen", "qwen_group", "qwen_mage"],
        default="qwen",
    )
    parser.add_argument(
        "--rewrite",
        choices=["none", "fast", "qwen", "qwen_fast"],
        default="none",
    )
    parser.add_argument(
        "--fast-strength",
        choices=["light", "medium", "strong", "ultra"],
        default="strong",
    )
    parser.add_argument("--rewrite-batch-size", type=int, default=2)
    parser.add_argument("--rewrite-max-new-tokens", type=int, default=768)
    parser.add_argument("--rewrite-limit", type=int, default=0)
    return parser.parse_args()


def setup_cache() -> None:
    root = "/mnt/pfs-am/jinyang.wang/project/ai"
    os.environ.setdefault("HF_HOME", f"{root}/.cache/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{root}/.cache/transformers")
    os.environ.setdefault("HF_DATASETS_CACHE", f"{root}/.cache/datasets")
    os.environ.setdefault("TORCH_HOME", f"{root}/.cache/torch")


def truncate_middle(text: str, max_chars: int) -> str:
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n[...]\n" + text[-tail:]


def classify_user_prompt(prompt: str, text: str, max_chars: int) -> str:
    return (
        f"Task prompt:\n{truncate_middle(prompt, max_chars // 3)}\n\n"
        f"Answer:\n{truncate_middle(text, max_chars)}\n\n"
        "Output only MACHINE:<0-100> or HUMAN:<0-100>."
    )


def parse_classification(raw: str) -> tuple[str | None, float | None]:
    normalized = str(raw).strip().upper()
    match = re.search(r"\b(MACHINE|HUMAN)\b\s*[:：]?\s*<?\s*(\d{1,3})?", normalized)
    if not match:
        return None, None
    label = match.group(1)
    confidence = 75.0
    if match.group(2):
        confidence = float(max(0, min(100, int(match.group(2)))))
    return label, confidence


def machine_score_from_label(label: str | None, confidence: float | None) -> float:
    if label is None:
        return 0.5
    conf = 0.75 if confidence is None else confidence / 100.0
    if label == "MACHINE":
        return conf
    return 1.0 - conf


def load_data(path: str, limit: int, sample: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"prompt", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    df = df.copy()
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    if limit > 0:
        df = df.iloc[:limit].copy()
    if sample > 0 and sample < len(df):
        if "label" in df.columns:
            parts = []
            for _, group in df.groupby("label", sort=False):
                take = min(len(group), max(1, sample // df["label"].nunique()))
                parts.append(group.sample(n=take, random_state=seed))
            df = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed)
            if len(df) > sample:
                df = df.sample(n=sample, random_state=seed)
        else:
            df = df.sample(n=sample, random_state=seed)
        df = df.sort_index().copy()
    return df


def classify_batch(
    runner: QwenTextRunner,
    df: pd.DataFrame,
    batch_size: int,
    max_chars: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    indices = list(df.index)
    for start in tqdm(range(0, len(indices), batch_size), desc="qwen classify"):
        batch_indices = indices[start : start + batch_size]
        system_prompts = [SYSTEM_CLASSIFY] * len(batch_indices)
        user_prompts = [
            classify_user_prompt(
                prompt=str(df.at[idx, "prompt"]),
                text=str(df.at[idx, "text"]),
                max_chars=max_chars,
            )
            for idx in batch_indices
        ]
        raw_outputs = runner.chat_batch(
            system_prompts,
            user_prompts,
            GenerationConfig(max_new_tokens=12, temperature=0.0, top_p=1.0),
        )
        for idx, raw in zip(batch_indices, raw_outputs):
            label, confidence = parse_classification(raw)
            rows.append(
                {
                    "row_index": int(idx),
                    "raw": raw,
                    "qwen_label": label or "UNKNOWN",
                    "qwen_confidence": confidence,
                    "qwen_machine_score": machine_score_from_label(label, confidence),
                }
            )
    return pd.DataFrame(rows)


def select_rows(
    df: pd.DataFrame,
    trace: pd.DataFrame,
    method: str,
    mage_model: str,
) -> pd.DataFrame:
    out = trace.copy()
    score = out["qwen_machine_score"].astype(float).to_numpy()

    if method == "qwen_mage":
        if not mage_model:
            raise ValueError("--selection qwen_mage requires --mage-model")
        detector = MageDetector.load(mage_model)
        probs_human = detector.prob_human(df["text"].tolist())
        mage_machine = 1.0 - probs_human
        fused = 0.65 * standardize_scores(score) + 0.35 * standardize_scores(mage_machine)
        out["mage_machine_score"] = mage_machine
        out["fused_machine_score"] = fused
        score = fused
    else:
        out["fused_machine_score"] = score

    selected = np.zeros(len(out), dtype=bool)
    if method == "qwen_group":
        row_to_pos = {int(row_index): i for i, row_index in enumerate(out["row_index"])}
        for _, group in df.groupby("prompt", sort=False):
            group_indices = [int(idx) for idx in group.index]
            if len(group_indices) == 1:
                pos = row_to_pos[group_indices[0]]
                selected[pos] = score[pos] >= 0.5
                continue
            quota = expected_machine_count(len(group_indices))
            scored = [
                (float(score[row_to_pos[idx]]), row_to_pos[idx])
                for idx in group_indices
            ]
            for _, pos in sorted(scored, reverse=True)[:quota]:
                selected[pos] = True
    else:
        selected = score > 0.5

    out["selected"] = selected.astype(int)
    return out


def evaluate_if_labeled(df: pd.DataFrame, trace: pd.DataFrame) -> dict:
    if "label" not in df.columns:
        return {}
    labels_machine = (df.loc[trace["row_index"], "label"].astype(int).to_numpy() == 0)
    selected = trace["selected"].astype(int).to_numpy() == 1
    score = trace["fused_machine_score"].astype(float).to_numpy()
    tp = int((selected & labels_machine).sum())
    fp = int((selected & ~labels_machine).sum())
    fn = int((~selected & labels_machine).sum())
    tn = int((~selected & ~labels_machine).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    acc = (tp + tn) / max(len(labels_machine), 1)
    return {
        "n": int(len(labels_machine)),
        "acc_machine_selection": float(acc),
        "precision_machine": float(precision),
        "recall_machine": float(recall),
        "f1_machine": float(f1),
        "auc_machine_positive": float(auc_score(labels_machine.astype(int), score)),
        "tp_machine": tp,
        "fp_machine": fp,
        "fn_machine": fn,
        "tn_machine": tn,
        "selected_count": int(selected.sum()),
    }


def rewrite_selected(
    runner: QwenTextRunner,
    df: pd.DataFrame,
    output_df: pd.DataFrame,
    selected_indices: list[int],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict] = []
    if args.rewrite_limit > 0:
        selected_indices = selected_indices[: args.rewrite_limit]

    if args.rewrite in {"fast", "qwen_fast"}:
        for idx in selected_indices:
            before = str(output_df.at[idx, "text"])
            after = fast_evasion_transform(before, strength=args.fast_strength)
            output_df.at[idx, "text"] = after
            rows.append(
                {
                    "row_index": int(idx),
                    "rewrite_stage": "fast",
                    "before_len": len(before),
                    "after_len": len(after),
                    "similarity": similarity(before, after),
                    "quality_penalty": quality_penalty(before, after),
                }
            )

    if args.rewrite in {"qwen", "qwen_fast"}:
        for start in tqdm(
            range(0, len(selected_indices), args.rewrite_batch_size),
            desc="qwen rewrite",
        ):
            batch = selected_indices[start : start + args.rewrite_batch_size]
            prompts = [str(df.at[idx, "prompt"]) for idx in batch]
            texts = [str(output_df.at[idx, "text"]) for idx in batch]
            rewrites = runner.rewrite_batch(
                prompts,
                texts,
                variant=0,
                max_new_tokens=args.rewrite_max_new_tokens,
            )
            for idx, before, candidate in zip(batch, texts, rewrites):
                candidate = clean_generation(candidate)
                penalty = quality_penalty(before, candidate) if candidate else 999.0
                after = candidate if candidate and penalty <= 2.75 else before
                if args.rewrite == "qwen_fast":
                    after = fast_evasion_transform(after, strength=args.fast_strength)
                output_df.at[idx, "text"] = after
                rows.append(
                    {
                        "row_index": int(idx),
                        "rewrite_stage": args.rewrite,
                        "before_len": len(before),
                        "after_len": len(after),
                        "similarity": similarity(before, after),
                        "quality_penalty": penalty,
                    }
                )
    return pd.DataFrame(rows)


def write_submission(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df[["prompt", "text"]].to_csv(
        path,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )


def main() -> None:
    args = parse_args()
    setup_cache()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input_csv, args.limit, args.sample, args.sample_seed)
    output_df = df[["prompt", "text"]].copy()

    runner = QwenTextRunner(args.model_path)
    trace = classify_batch(runner, df, args.batch_size, args.max_chars)
    trace = select_rows(df, trace, args.selection, args.mage_model)
    metrics = evaluate_if_labeled(df, trace)

    selected_indices = trace.loc[trace["selected"] == 1, "row_index"].astype(int).tolist()
    rewrite_trace = pd.DataFrame()
    if args.rewrite != "none" and selected_indices:
        rewrite_trace = rewrite_selected(runner, df, output_df, selected_indices, args)

    trace.to_csv(run_dir / "qwen_classification_trace.csv", index=False, encoding="utf-8")
    if not rewrite_trace.empty:
        rewrite_trace.to_csv(run_dir / "qwen_rewrite_trace.csv", index=False, encoding="utf-8")
    write_submission(output_df, args.output_csv)

    summary = {
        "input_csv": args.input_csv,
        "output_csv": args.output_csv,
        "rows": int(len(df)),
        "selection": args.selection,
        "rewrite": args.rewrite,
        "selected_count": int(len(selected_indices)),
        "selected_rate": float(len(selected_indices) / max(len(df), 1)),
        "metrics": metrics,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
