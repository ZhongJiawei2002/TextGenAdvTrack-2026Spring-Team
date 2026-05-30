from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasion.qwen_text import QwenTextRunner
from evasion.selection import (
    select_pairwise_heuristic,
    select_pairwise_qwen,
    select_with_oracle,
)
from evasion.text_features import (
    candidate_rank_score,
    clean_generation,
    heuristic_machine_score,
    quality_penalty,
    safe_len,
    similarity,
)
from evasion.visualize import save_basic_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--model-path",
        default="/mnt/pfs-am/yihang.zhao/models/qwen2.5_7B",
    )
    parser.add_argument(
        "--selection",
        choices=["oracle", "qwen_pair", "pair_heuristic"],
        default="qwen_pair",
    )
    parser.add_argument("--num-candidates", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rewrite-max-new-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-visuals", action="store_true")
    return parser.parse_args()


def load_data(path: str, limit: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"prompt", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {sorted(missing)}")
    df = df.copy()
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    if limit and limit > 0:
        df = df.iloc[:limit].copy()
    return df


def choose_best_candidate(original: str, candidates: list[str]) -> tuple[str, dict]:
    cleaned = [clean_generation(c) for c in candidates if clean_generation(c)]
    if not cleaned:
        return original, {
            "candidate_count": 0,
            "best_rank_score": None,
            "quality_penalty": None,
        }
    ranked = sorted(
        cleaned,
        key=lambda item: candidate_rank_score(original, item),
    )
    best = ranked[0]
    penalty = quality_penalty(original, best)
    if penalty > 2.5:
        best = original
    return best, {
        "candidate_count": len(cleaned),
        "best_rank_score": candidate_rank_score(original, best),
        "quality_penalty": quality_penalty(original, best),
    }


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
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(
        "HF_HOME",
        "/mnt/pfs-am/jinyang.wang/project/ai/.cache/huggingface",
    )
    os.environ.setdefault(
        "TRANSFORMERS_CACHE",
        "/mnt/pfs-am/jinyang.wang/project/ai/.cache/transformers",
    )
    os.environ.setdefault(
        "HF_DATASETS_CACHE",
        "/mnt/pfs-am/jinyang.wang/project/ai/.cache/datasets",
    )
    os.environ.setdefault(
        "TORCH_HOME",
        "/mnt/pfs-am/jinyang.wang/project/ai/.cache/torch",
    )

    df = load_data(args.input_csv, args.limit)
    output_df = df[["prompt", "text"]].copy()

    needs_qwen = args.selection == "qwen_pair" or args.num_candidates > 0
    runner = QwenTextRunner(args.model_path) if needs_qwen else None

    if args.selection == "oracle":
        selection = select_with_oracle(df)
    elif args.selection == "pair_heuristic":
        selection = select_pairwise_heuristic(df)
    else:
        if runner is None:
            raise RuntimeError("qwen_pair selection requires Qwen runner")
        selection = select_pairwise_qwen(df, runner)

    pd.DataFrame(selection.decisions).to_csv(
        run_dir / "selection_trace.csv",
        index=False,
        encoding="utf-8",
    )

    selected = selection.row_indices
    selected_indices = [idx for idx in df.index if int(idx) in selected]
    candidates_by_idx: dict[int, list[str]] = {int(idx): [] for idx in selected_indices}
    candidate_log_path = run_dir / "rewrite_candidates.jsonl"
    if candidate_log_path.exists() and not args.resume:
        candidate_log_path.unlink()

    if selected_indices and args.num_candidates > 0:
        if runner is None:
            raise RuntimeError("rewriting requires Qwen runner")
        with open(candidate_log_path, "a", encoding="utf-8") as log_file:
            for variant in range(args.num_candidates):
                iterator = range(0, len(selected_indices), max(args.batch_size, 1))
                for start in tqdm(
                    iterator,
                    desc=f"generating variant {variant}",
                    total=(len(selected_indices) + max(args.batch_size, 1) - 1)
                    // max(args.batch_size, 1),
                ):
                    batch_indices = selected_indices[
                        start : start + max(args.batch_size, 1)
                    ]
                    prompts = [str(df.at[idx, "prompt"]) for idx in batch_indices]
                    texts = [str(df.at[idx, "text"]) for idx in batch_indices]
                    try:
                        if args.batch_size > 1:
                            outputs = runner.rewrite_batch(
                                prompts=prompts,
                                texts=texts,
                                variant=variant,
                                max_new_tokens=args.rewrite_max_new_tokens,
                            )
                        else:
                            outputs = [
                                runner.rewrite(
                                    prompt=prompt,
                                    text=text,
                                    variant=variant,
                                )
                                for prompt, text in zip(prompts, texts)
                            ]
                    except Exception as exc:
                        print(
                            f"[warn] batch rewrite failed at rows "
                            f"{batch_indices[0]}-{batch_indices[-1]}: {exc}"
                        )
                        outputs = ["" for _ in batch_indices]

                    for idx, output in zip(batch_indices, outputs):
                        candidates_by_idx[int(idx)].append(output)
                        log_file.write(
                            json.dumps(
                                {
                                    "row_index": int(idx),
                                    "variant": variant,
                                    "candidate": output,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    log_file.flush()

    trace_rows: list[dict] = []
    for idx in tqdm(df.index, desc="rewriting"):
        original = str(df.at[idx, "text"])
        rewritten = original
        meta = {
            "candidate_count": 0,
            "best_rank_score": None,
            "quality_penalty": None,
        }
        if int(idx) in selected:
            candidates = candidates_by_idx.get(int(idx), [])
            rewritten, meta = choose_best_candidate(original, candidates)
            output_df.at[idx, "text"] = rewritten

        trace_rows.append(
            {
                "row_index": int(idx),
                "selected": int(int(idx) in selected),
                "original_len": safe_len(original),
                "rewritten_len": safe_len(rewritten),
                "length_ratio": safe_len(rewritten) / max(safe_len(original), 1),
                "similarity": similarity(original, rewritten),
                "machine_score_before": heuristic_machine_score(original),
                "machine_score_after": heuristic_machine_score(rewritten),
                **meta,
            }
        )

        if len(trace_rows) % 100 == 0:
            write_submission(output_df, args.output_csv)
            pd.DataFrame(trace_rows).to_csv(
                run_dir / "rewrite_trace.csv",
                index=False,
                encoding="utf-8",
            )

    write_submission(output_df, args.output_csv)
    pd.DataFrame(trace_rows).to_csv(
        run_dir / "rewrite_trace.csv",
        index=False,
        encoding="utf-8",
    )
    if not args.no_visuals:
        save_basic_plots(run_dir)
    print(f"Saved submission to {args.output_csv}")
    print(f"Saved run artifacts to {run_dir}")


if __name__ == "__main__":
    main()
