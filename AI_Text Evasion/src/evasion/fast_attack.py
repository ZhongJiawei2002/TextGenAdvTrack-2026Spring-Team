from __future__ import annotations

import re


ZWSP = "\u200b"
ZWNJ = "\u200c"

_HOMOGLYPHS = {
    "a": "а",
    "e": "е",
    "o": "о",
    "p": "р",
    "c": "с",
    "y": "у",
    "x": "х",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}


_ENGLISH_REPLACEMENTS = [
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bdoes not\b", re.I), "doesn't"),
    (re.compile(r"\bdid not\b", re.I), "didn't"),
    (re.compile(r"\bit is\b", re.I), "it's"),
    (re.compile(r"\bthat is\b", re.I), "that's"),
    (re.compile(r"\bthere is\b", re.I), "there's"),
    (re.compile(r"\bthey are\b", re.I), "they're"),
    (re.compile(r"\bwe are\b", re.I), "we're"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bIn conclusion,\s*", re.I), "Overall, "),
    (re.compile(r"\bIt is important to note that\s*", re.I), "Worth noting, "),
    (re.compile(r"\bAdditionally,\s*", re.I), "Also, "),
    (re.compile(r"\bFurthermore,\s*", re.I), "Also, "),
    (re.compile(r"\bTherefore,\s*", re.I), "So, "),
]


def _latin_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if c.isalpha() and ord(c) < 128) / len(chars)


def phrase_humanize(text: str) -> str:
    result = str(text)
    if _latin_ratio(result) < 0.45:
        return result
    for pattern, replacement in _ENGLISH_REPLACEMENTS:
        result = pattern.sub(replacement, result)
    return result


def apply_homoglyphs(text: str, step: int = 4) -> str:
    out: list[str] = []
    seen = 0
    for ch in str(text):
        replacement = _HOMOGLYPHS.get(ch)
        if replacement:
            seen += 1
            if seen % step == 0:
                out.append(replacement)
                continue
        out.append(ch)
    return "".join(out)


def insert_invisible_marks(text: str, strength: str = "medium") -> str:
    text = str(text)
    if not text:
        return text
    if strength == "light":
        alpha_step, space_step = 23, 17
    elif strength == "max":
        alpha_step, space_step = 2, 1
    elif strength == "ultra":
        alpha_step, space_step = 4, 3
    elif strength == "strong":
        alpha_step, space_step = 9, 7
    else:
        alpha_step, space_step = 15, 11

    out: list[str] = []
    alpha_seen = 0
    space_seen = 0
    for ch in text:
        out.append(ch)
        if ch.isspace():
            space_seen += 1
            if space_seen % space_step == 0:
                out.append(ZWNJ)
        elif ch.isalpha() or ("\u4e00" <= ch <= "\u9fff"):
            alpha_seen += 1
            if alpha_seen % alpha_step == 0:
                out.append(ZWSP)
    return "".join(out)


def fast_evasion_transform(text: str, strength: str = "medium") -> str:
    text = phrase_humanize(text)
    if strength == "homoglyph_max":
        text = apply_homoglyphs(text, step=4)
        return insert_invisible_marks(text, strength="max")
    return insert_invisible_marks(text, strength=strength)
