from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .text_features import FEATURE_KEYS, feature_dict


BOILERPLATE_PATTERNS = [
    "in conclusion",
    "in summary",
    "overall",
    "furthermore",
    "moreover",
    "additionally",
    "however",
    "therefore",
    "as a result",
    "on the other hand",
    "it is important",
    "this essay",
    "this article",
    "plays a crucial role",
    "it should be noted",
]

CONTRACTION_PATTERNS = [
    "n't",
    "'re",
    "'ve",
    "'ll",
    "'d",
    "'m",
    "can't",
    "won't",
    "it's",
    "that's",
    "there's",
]

EXTRA_FEATURE_KEYS = [
    "log_prompt_len",
    "log_len_ratio",
    "word_count_log",
    "avg_word_len",
    "upper_alpha",
    "semicolon",
    "question",
    "exclaim",
    "paren",
    "ch_period",
    "ch_comma",
    "bullets",
    "starts_space",
    "boiler",
    "contract",
    "first_person",
    "second_person",
    "article_the",
    "article_a",
    "visible_ascii_ratio",
    "unique_char_ratio",
]

SUPERVISED_FEATURE_KEYS = FEATURE_KEYS + EXTRA_FEATURE_KEYS


_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']+")
_WORD_RE = re.compile(r"[\w']+", re.UNICODE)
_FIRST_PERSON_RE = re.compile(r"\b(i|me|my|mine|we|our|us)\b")
_SECOND_PERSON_RE = re.compile(r"\b(you|your|yours)\b")
_THE_RE = re.compile(r"\bthe\b")
_A_AN_RE = re.compile(r"\b(a|an)\b")


@dataclass
class LinearSelector:
    feature_keys: list[str]
    medians: list[float]
    iqrs: list[float]
    weights: list[float]
    l2: float

    def transform(self, rows: list[dict[str, float]]) -> np.ndarray:
        raw = np.array([[row.get(key, 0.0) for key in self.feature_keys] for row in rows])
        medians = np.array(self.medians)
        iqrs = np.maximum(np.array(self.iqrs), 1e-9)
        return np.clip((raw - medians) / iqrs, -5.0, 5.0)

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        rows = build_feature_rows(df)
        matrix = self.transform(rows)
        return matrix @ np.array(self.weights)


def extra_feature_dict(text: str, prompt: str) -> dict[str, float]:
    text = str(text)
    prompt = str(prompt)
    text_len = max(len(text), 1)
    prompt_len = max(len(prompt), 1)
    lower = text.lower()
    english_words = _EN_WORD_RE.findall(text)
    words = _WORD_RE.findall(lower)
    word_count = max(len(words), 1)
    english_word_count = max(len(english_words), 1)

    return {
        "log_prompt_len": math.log1p(prompt_len),
        "log_len_ratio": math.log1p(text_len / prompt_len),
        "word_count_log": math.log1p(len(words)),
        "avg_word_len": sum(len(word) for word in words) / word_count,
        "upper_alpha": sum(1 for char in text if char.isupper()) / text_len,
        "semicolon": text.count(";") / text_len,
        "question": (text.count("?") + text.count("？")) / text_len,
        "exclaim": (text.count("!") + text.count("！")) / text_len,
        "paren": (
            text.count("(")
            + text.count(")")
            + text.count("（")
            + text.count("）")
        )
        / text_len,
        "ch_period": text.count("。") / text_len,
        "ch_comma": text.count("，") / text_len,
        "bullets": (text.count("\n-") + text.count("\n*") + text.count("•")) / text_len,
        "starts_space": float(text[:1].isspace()),
        "boiler": sum(lower.count(pattern) for pattern in BOILERPLATE_PATTERNS)
        / word_count,
        "contract": sum(lower.count(pattern) for pattern in CONTRACTION_PATTERNS)
        / word_count,
        "first_person": len(_FIRST_PERSON_RE.findall(lower)) / english_word_count,
        "second_person": len(_SECOND_PERSON_RE.findall(lower)) / english_word_count,
        "article_the": len(_THE_RE.findall(lower)) / english_word_count,
        "article_a": len(_A_AN_RE.findall(lower)) / english_word_count,
        "visible_ascii_ratio": sum(1 for char in text if 32 <= ord(char) < 127)
        / text_len,
        "unique_char_ratio": len(set(text)) / text_len,
    }


def build_feature_rows(df: pd.DataFrame) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for prompt, text in zip(df["prompt"].astype(str), df["text"].astype(str)):
        row = feature_dict(text)
        row.update(extra_feature_dict(text, prompt))
        rows.append(row)
    return rows


def fit_linear_selector(
    validation_df: pd.DataFrame,
    *,
    l2: float = 0.01,
    maxiter: int = 500,
) -> LinearSelector:
    if "label" not in validation_df.columns:
        raise ValueError("supervised selector requires a validation CSV with label column")

    rows = build_feature_rows(validation_df)
    raw = np.array([[row[key] for key in SUPERVISED_FEATURE_KEYS] for row in rows])
    medians = np.median(raw, axis=0)
    q1 = np.quantile(raw, 0.25, axis=0)
    q3 = np.quantile(raw, 0.75, axis=0)
    iqrs = np.maximum(q3 - q1, 1e-9)
    matrix = np.clip((raw - medians) / iqrs, -5.0, 5.0)
    labels = (validation_df["label"].astype(int).values == 0).astype(float)

    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        logits = matrix @ weights
        objective = np.mean(np.logaddexp(0.0, logits) - labels * logits)
        objective += 0.5 * l2 * float(np.mean(weights * weights))
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        grad = matrix.T @ (probs - labels) / len(labels)
        grad += l2 * weights / len(weights)
        return float(objective), grad

    result = minimize(
        fun=lambda weights: loss(weights),
        x0=np.zeros(len(SUPERVISED_FEATURE_KEYS), dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )
    return LinearSelector(
        feature_keys=list(SUPERVISED_FEATURE_KEYS),
        medians=[float(value) for value in medians],
        iqrs=[float(value) for value in iqrs],
        weights=[float(value) for value in result.x],
        l2=float(l2),
    )
