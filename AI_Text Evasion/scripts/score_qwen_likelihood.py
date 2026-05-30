from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.mage_detector import auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--model-path",
        default="/mnt/pfs-am/yihang.zhao/models/qwen2.5_7B",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-chars", type=int, default=2800)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--flush-every", type=int, default=500)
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


def build_prefix(prompt: str) -> str:
    return f"Task:\n{prompt}\n\nAnswer:\n"


def score_batch(
    tokenizer,
    model,
    prompts: list[str],
    texts: list[str],
    max_chars: int,
    max_length: int,
) -> list[dict]:
    prefixes = [build_prefix(truncate_middle(prompt, max_chars // 3)) for prompt in prompts]
    full_texts = [
        prefix + truncate_middle(text, max_chars)
        for prefix, text in zip(prefixes, texts)
    ]
    prefix_inputs = tokenizer(prefixes, add_special_tokens=False)
    prefix_lens = [len(ids) for ids in prefix_inputs["input_ids"]]
    inputs = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    ).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits

    input_ids = inputs.input_ids
    attention = inputs.attention_mask
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_attention = attention[:, 1:]
    losses = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape(shift_labels.shape)

    out: list[dict] = []
    for i, prefix_len in enumerate(prefix_lens):
        label_positions = torch.arange(shift_labels.shape[1], device=shift_labels.device) + 1
        mask = (label_positions >= prefix_len) & (shift_attention[i] > 0)
        token_count = int(mask.sum().item())
        if token_count == 0:
            mean_nll = float("nan")
            total_nll = float("nan")
        else:
            selected = losses[i][mask]
            total_nll = float(selected.sum().item())
            mean_nll = float(selected.mean().item())
        out.append(
            {
                "answer_tokens": token_count,
                "mean_nll": mean_nll,
                "total_nll": total_nll,
                "machine_score_likelihood": -mean_nll if np.isfinite(mean_nll) else 0.0,
            }
        )
    return out


def evaluate(df: pd.DataFrame, trace: pd.DataFrame) -> dict:
    if "label" not in df.columns:
        return {}
    labels_machine = (df.loc[trace["row_index"], "label"].astype(int).to_numpy() == 0).astype(int)
    scores = trace["machine_score_likelihood"].astype(float).to_numpy()
    finite = np.isfinite(scores)
    if not finite.all():
        labels_machine = labels_machine[finite]
        scores = scores[finite]
    threshold = float(np.median(scores))
    pred = scores >= threshold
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
        "median_threshold_acc": float((tp + tn) / max(len(scores), 1)),
        "median_threshold_precision_machine": float(precision),
        "median_threshold_recall_machine": float(recall),
        "median_threshold_f1_machine": float(f1),
        "tp_machine": tp,
        "fp_machine": fp,
        "fn_machine": fn,
        "tn_machine": tn,
    }


def main() -> None:
    args = parse_args()
    setup_cache()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input_csv, args.limit, args.sample, args.sample_seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    rows: list[dict] = []
    indices = list(df.index)
    for start in tqdm(range(0, len(indices), args.batch_size), desc="qwen likelihood"):
        batch_indices = indices[start : start + args.batch_size]
        batch_scores = score_batch(
            tokenizer=tokenizer,
            model=model,
            prompts=[str(df.at[idx, "prompt"]) for idx in batch_indices],
            texts=[str(df.at[idx, "text"]) for idx in batch_indices],
            max_chars=args.max_chars,
            max_length=args.max_length,
        )
        for idx, item in zip(batch_indices, batch_scores):
            rows.append({"row_index": int(idx), **item})
        if args.flush_every > 0 and len(rows) % args.flush_every == 0:
            pd.DataFrame(rows).to_csv(
                run_dir / "qwen_likelihood_trace.partial.csv",
                index=False,
                encoding="utf-8",
            )

    trace = pd.DataFrame(rows)
    trace.to_csv(run_dir / "qwen_likelihood_trace.csv", index=False, encoding="utf-8")
    summary = {
        "input_csv": args.input_csv,
        "rows": int(len(df)),
        "metrics": evaluate(df, trace),
        "mean_nll_mean": float(trace["mean_nll"].mean()),
        "mean_nll_median": float(trace["mean_nll"].median()),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
