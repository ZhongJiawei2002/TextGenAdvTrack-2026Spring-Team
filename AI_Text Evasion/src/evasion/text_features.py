from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher


_SENTENCE_SPLIT_RE = re.compile(r"[.!?。！？；;]+")
_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def clean_generation(text: str) -> str:
    text = str(text).strip()
    prefixes = [
        "改写结果：",
        "改写结果:",
        "重写结果：",
        "重写结果:",
        "答案：",
        "答案:",
        "Output:",
        "Rewritten text:",
    ]
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1].strip()
    return text


def safe_len(text: str) -> int:
    return len(str(text))


def char_script_ratios(text: str) -> dict[str, float]:
    text = str(text)
    n = max(len(text), 1)
    counts = {
        "cjk": 0,
        "latin": 0,
        "digit": 0,
        "space": 0,
        "punct": 0,
        "other": 0,
    }
    for ch in text:
        code = ord(ch)
        category = unicodedata.category(ch)
        if "\u4e00" <= ch <= "\u9fff":
            counts["cjk"] += 1
        elif ch.isalpha() and code < 128:
            counts["latin"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        elif ch.isspace():
            counts["space"] += 1
        elif category.startswith("P"):
            counts["punct"] += 1
        else:
            counts["other"] += 1
    return {k: v / n for k, v in counts.items()}


def sentence_lengths(text: str) -> list[int]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(str(text)) if p.strip()]
    return [len(p) for p in parts] or [len(str(text))]


def repetition_ratio(text: str, ngram: int = 4) -> float:
    text = str(text)
    if len(text) < ngram:
        return 0.0
    grams = [text[i : i + ngram] for i in range(len(text) - ngram + 1)]
    counts = Counter(grams)
    repeated = sum(v - 1 for v in counts.values() if v > 1)
    return repeated / max(len(grams), 1)


def lexical_diversity(text: str) -> float:
    words = _WORD_RE.findall(str(text).lower())
    if not words:
        chars = [c for c in str(text) if not c.isspace()]
        return len(set(chars)) / max(len(chars), 1)
    return len(set(words)) / max(len(words), 1)


def regularity_score(text: str) -> float:
    lengths = sentence_lengths(text)
    if len(lengths) <= 1:
        return 0.5
    mean = sum(lengths) / len(lengths)
    variance = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    cv = math.sqrt(variance) / max(mean, 1)
    return 1.0 / (1.0 + cv)


def heuristic_machine_score(text: str) -> float:
    """A lightweight prior used only for ranking candidates.

    It is intentionally simple and dataset-agnostic. Higher values mean the text
    looks more template-like or machine-like.
    """

    text = str(text)
    ratios = char_script_ratios(text)
    length = len(text)
    div = lexical_diversity(text)
    rep = repetition_ratio(text)
    regular = regularity_score(text)
    sent_count = len(sentence_lengths(text))

    length_prior = min(length / 1200.0, 1.0)
    low_diversity = 1.0 - min(div, 1.0)
    many_sentences = min(sent_count / 12.0, 1.0)
    tidy_punct = 1.0 - min(ratios["punct"] * 10, 1.0)

    score = (
        0.25 * length_prior
        + 0.25 * low_diversity
        + 0.20 * regular
        + 0.15 * many_sentences
        + 0.10 * tidy_punct
        + 0.05 * min(rep * 5, 1.0)
    )
    return float(max(0.0, min(1.0, score)))


FEATURE_KEYS = [
    "log_len",
    "sent_count",
    "avg_sent_len",
    "sent_cv",
    "lex_div",
    "rep4",
    "newline",
    "comma",
    "period",
    "quote",
    "dash",
    "colon",
    "cjk",
    "latin",
    "digit",
    "space",
    "punct",
    "other",
]


OPTIMIZED_WEIGHTS = {
    "log_len": 1.170651,
    "sent_count": -5.551158,
    "avg_sent_len": -0.527197,
    "sent_cv": -2.454992,
    "lex_div": -5.218357,
    "rep4": 4.374518,
    "newline": 0.453575,
    "comma": -0.861620,
    "period": 1.622371,
    "quote": -0.312783,
    "dash": -1.041764,
    "colon": 0.110107,
    "cjk": 0.649672,
    "latin": 2.651505,
    "digit": -1.139834,
    "space": -3.309118,
    "punct": -0.634659,
    "other": -1.479445,
}


def feature_dict(text: str) -> dict[str, float]:
    text = str(text)
    length = len(text)
    lengths = sentence_lengths(text)
    mean = sum(lengths) / len(lengths)
    variance = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    ratios = char_script_ratios(text)
    base = {
        "log_len": math.log1p(length),
        "sent_count": float(len(lengths)),
        "avg_sent_len": mean,
        "sent_cv": math.sqrt(variance) / max(mean, 1),
        "lex_div": lexical_diversity(text),
        "rep4": repetition_ratio(text, 4),
        "newline": text.count("\n") / max(length, 1),
        "comma": text.count(",") / max(length, 1),
        "period": text.count(".") / max(length, 1),
        "quote": (text.count('"') + text.count("'")) / max(length, 1),
        "dash": text.count("-") / max(length, 1),
        "colon": text.count(":") / max(length, 1),
    }
    base.update(ratios)
    return base


def robust_feature_stats(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    if not rows:
        return {key: {"median": 0.0, "iqr": 1.0} for key in FEATURE_KEYS}
    for key in FEATURE_KEYS:
        values = sorted(float(row.get(key, 0.0)) for row in rows)
        n = len(values)
        q1 = values[n // 4]
        median = values[n // 2]
        q3 = values[(3 * n) // 4]
        stats[key] = {"median": median, "iqr": max(q3 - q1, 1e-9)}
    return stats


def optimized_machine_score(
    features: dict[str, float],
    stats: dict[str, dict[str, float]],
) -> float:
    score = 0.0
    for key in FEATURE_KEYS:
        median = stats[key]["median"]
        iqr = stats[key]["iqr"]
        z = (float(features.get(key, 0.0)) - median) / iqr
        z = max(-5.0, min(5.0, z))
        score += OPTIMIZED_WEIGHTS[key] * z
    return float(score)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, str(a), str(b)).ratio()


def quality_penalty(original: str, candidate: str) -> float:
    original = str(original)
    candidate = clean_generation(candidate)
    if not candidate:
        return 999.0

    orig_len = max(len(original), 1)
    cand_len = len(candidate)
    len_ratio = cand_len / orig_len
    sim = similarity(original, candidate)
    orig_scripts = char_script_ratios(original)
    cand_scripts = char_script_ratios(candidate)

    penalty = 0.0
    if len_ratio < 0.55:
        penalty += (0.55 - len_ratio) * 4
    if len_ratio > 1.55:
        penalty += (len_ratio - 1.55) * 4
    if sim < 0.28:
        penalty += (0.28 - sim) * 5
    if sim > 0.985 and cand_len > 80:
        penalty += 0.7
    for key in ("cjk", "latin", "digit"):
        penalty += abs(orig_scripts[key] - cand_scripts[key]) * 1.5
    if "```" in candidate or "\n\n" in candidate:
        penalty += 1.0
    return float(penalty)


def candidate_rank_score(original: str, candidate: str) -> float:
    candidate = clean_generation(candidate)
    return heuristic_machine_score(candidate) + quality_penalty(original, candidate)
