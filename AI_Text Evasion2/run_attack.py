import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from attacks import Candidate, HeuristicAttack
from attacks.heuristic import simple_similarity


def parse_args():
    parser = argparse.ArgumentParser(description="Generate semantics-preserving evasion CSV.")
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Use val to attack only label=0 rows; use test to attack every row.",
    )
    parser.add_argument("--input-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--modify-unlabeled", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=48)
    parser.add_argument("--min-similarity", type=float, default=0.82)
    parser.add_argument("--surrogate-model", default=None)
    parser.add_argument(
        "--attack-only-low-human",
        action="store_true",
        help="For unlabeled data, use the surrogate to skip texts already scored as likely human.",
    )
    parser.add_argument("--human-threshold", type=float, default=0.5)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--detector-batch-size", type=int, default=32)
    parser.add_argument(
        "--selection-batch-size",
        type=int,
        default=64,
        help="Number of dataset rows whose candidates are scored together by the surrogate.",
    )
    parser.add_argument(
        "--candidate-score-limit",
        type=int,
        default=24,
        help="Maximum candidates per modified row to score with the surrogate. Use 0 for no limit.",
    )
    opts = parser.parse_args()
    resolve_default_paths(opts)
    return opts


def resolve_default_paths(opts):
    if opts.input_path is None:
        if opts.split == "test":
            opts.input_path = "data/UCAS_AISAD_TEXT-test1.csv"
        else:
            opts.input_path = "data/UCAS_AISAD_TEXT-val.csv"

    if opts.output_path is None:
        if opts.split == "test":
            opts.output_path = "data/UCAS_AISAD_TEXT-test1_evasion.csv"
        else:
            opts.output_path = "data/UCAS_AISAD_TEXT-val_evasion.csv"


def load_detector(opts):
    if not opts.surrogate_model:
        return None
    try:
        from detectors import HFDetector
    except ModuleNotFoundError:
        HFDetector = LocalHFDetector

    return HFDetector(
        opts.surrogate_model,
        device=opts.device,
        max_length=opts.max_length,
        batch_size=opts.detector_batch_size,
    )


class LocalHFDetector:
    """Fallback detector used when the optional detectors package is unavailable."""

    def __init__(
        self,
        model_path: str,
        device: Optional[int] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

        if device is None:
            device = 0 if torch.cuda.is_available() else -1

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.batch_size = max(1, int(batch_size))
        self.pipe = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            top_k=None,
            truncation=True,
            max_length=max_length,
        )

    def score_human(self, texts) -> List[float]:
        outputs = self.pipe(list(texts), batch_size=self.batch_size)
        return [self._extract_human_probability(output) for output in outputs]

    @staticmethod
    def _extract_human_probability(prediction) -> float:
        if prediction and isinstance(prediction[0], list):
            prediction = prediction[0]

        score_map = {item["label"].lower(): float(item["score"]) for item in prediction}
        for label in ("label_1", "1", "human", "human_text", "real"):
            if label in score_map:
                return score_map[label]
        for label in ("label_0", "0", "machine", "machine_text", "ai", "fake"):
            if label in score_map:
                return 1.0 - score_map[label]
        raise ValueError(f"Cannot infer human probability from prediction: {prediction}")


def should_modify(row, opts) -> bool:
    if opts.split == "test":
        return True
    if opts.label_column not in row or pd.isna(row[opts.label_column]):
        return opts.modify_unlabeled
    return int(row[opts.label_column]) == 0


def filter_candidates(
    original: str,
    candidates: List[Candidate],
    min_similarity: float,
) -> List[Candidate]:
    filtered = [
        candidate
        for candidate in candidates
        if simple_similarity(original, candidate.text) >= min_similarity
    ]
    return filtered or [candidates[0]]


def limit_candidates(candidates: List[Candidate], limit: int) -> List[Candidate]:
    if limit <= 0 or len(candidates) <= limit:
        return candidates

    # Keep the original fallback plus a bias toward the later, more composed rewrites.
    original = candidates[:1]
    modified = [candidate for candidate in candidates[1:] if candidate.text != candidates[0].text]
    if not modified:
        return candidates[:limit]

    keep_modified = max(1, limit - len(original))
    return original + modified[-keep_modified:]


def choose_candidate(
    original: str,
    candidates: List[Candidate],
    detector,
    min_similarity: float,
) -> Tuple[Candidate, Optional[float]]:
    filtered = filter_candidates(original, candidates, min_similarity)
    if detector is None:
        return filtered[-1], None

    scores = detector.score_human([candidate.text for candidate in filtered])
    best_idx = max(range(len(filtered)), key=lambda idx: scores[idx])
    return filtered[best_idx], scores[best_idx]


def batched_ranges(total: int, batch_size: int):
    batch_size = max(1, int(batch_size))
    for start in range(0, total, batch_size):
        yield start, min(start + batch_size, total)


def score_originals_for_skip(items: List[Dict], detector, opts):
    if opts.split == "test" or detector is None or not opts.attack_only_low_human:
        return

    score_item_indices = []
    score_texts = []
    for item_idx, item in enumerate(items):
        row = item["row"]
        unlabeled = opts.label_column not in row or pd.isna(row[opts.label_column])
        if item["modify"] and unlabeled:
            score_item_indices.append(item_idx)
            score_texts.append(item["original_text"])

    if not score_texts:
        return

    scores = detector.score_human(score_texts)
    for item_idx, score in zip(score_item_indices, scores):
        items[item_idx]["original_human_score"] = score
        if score >= opts.human_threshold:
            items[item_idx]["modify"] = False


def select_candidates_for_batch(items: List[Dict], attack, detector, opts):
    flat_texts = []
    candidate_spans = []

    for item_idx, item in enumerate(items):
        if not item["modify"]:
            continue

        candidates = attack.generate(item["original_text"])
        filtered = filter_candidates(item["original_text"], candidates, opts.min_similarity)
        filtered = limit_candidates(filtered, opts.candidate_score_limit)
        item["filtered_candidates"] = filtered

        if detector is None:
            chosen = filtered[-1]
            item["chosen"] = chosen
            item["chosen_human_score"] = None
            continue

        start = len(flat_texts)
        flat_texts.extend(candidate.text for candidate in filtered)
        candidate_spans.append((item_idx, start, len(flat_texts)))

    if detector is None or not flat_texts:
        return

    scores = detector.score_human(flat_texts)
    for item_idx, start, end in candidate_spans:
        local_scores = scores[start:end]
        best_offset = max(range(len(local_scores)), key=lambda idx: local_scores[idx])
        items[item_idx]["chosen"] = items[item_idx]["filtered_candidates"][best_offset]
        items[item_idx]["chosen_human_score"] = local_scores[best_offset]


def build_item(idx, row, opts):
    prompt = "" if pd.isna(row[opts.prompt_column]) else str(row[opts.prompt_column])
    original_text = "" if pd.isna(row[opts.text_column]) else str(row[opts.text_column])
    return {
        "row_id": idx,
        "row": row,
        "prompt": prompt,
        "original_text": original_text,
        "modify": should_modify(row, opts),
        "original_human_score": None,
        "chosen_human_score": None,
        "chosen": None,
    }


def finalize_item(item):
    original_text = item["original_text"]
    chosen = item["chosen"]
    if item["modify"] and chosen is not None:
        text = chosen.text
    else:
        text = original_text

    output_row = {"prompt": item["prompt"], "text": text}
    return output_row, text != original_text


def main():
    opts = parse_args()
    started = time.time()
    data = pd.read_csv(opts.input_path)

    required = {opts.prompt_column, opts.text_column}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    detector = load_detector(opts)
    attack = HeuristicAttack(max_candidates=opts.max_candidates)

    output_rows = []
    modified_count = 0

    progress = tqdm(total=len(data), desc="Generating evasions")
    for start, end in batched_ranges(len(data), opts.selection_batch_size):
        chunk = data.iloc[start:end]
        items = [build_item(idx, row, opts) for idx, row in chunk.iterrows()]
        score_originals_for_skip(items, detector, opts)
        select_candidates_for_batch(items, attack, detector, opts)

        for item in items:
            output_row, modified = finalize_item(item)
            output_rows.append(output_row)
            modified_count += int(modified)
        progress.update(len(items))
    progress.close()

    os.makedirs(os.path.dirname(opts.output_path) or ".", exist_ok=True)
    pd.DataFrame(output_rows).to_csv(opts.output_path, index=False, encoding="utf-8")

    elapsed = time.time() - started
    print(f"Saved evasion CSV to {opts.output_path}")
    print(f"Modified {modified_count}/{len(data)} rows in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
