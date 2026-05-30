import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class Candidate:
    text: str
    method: str


class HeuristicAttack:
    """Lightweight multilingual candidate generator.

    The methods are intentionally conservative: they change style and surface
    form without relying on a remote LLM or external linguistic packages.
    """

    EN_REPLACEMENTS = {
        "Additionally": "Also",
        "Additionally,": "Also,",
        "Furthermore": "Also",
        "Furthermore,": "Also,",
        "Moreover": "On top of that",
        "Moreover,": "On top of that,",
        "Therefore": "So",
        "Therefore,": "So,",
        "However": "But",
        "However,": "That said,",
        "utilize": "use",
        "utilizes": "uses",
        "utilized": "used",
        "demonstrate": "show",
        "demonstrates": "shows",
        "approximately": "roughly",
        "significant": "important",
        "individuals": "people",
        "commence": "start",
        "terminate": "end",
    }

    EN_CONTRACTIONS = {
        "It is": "It's",
        "it is": "it's",
        "That is": "That's",
        "that is": "that's",
        "There is": "There's",
        "there is": "there's",
        "I am": "I'm",
        "do not": "don't",
        "does not": "doesn't",
        "did not": "didn't",
        "cannot": "can't",
        "can not": "can't",
        "will not": "won't",
        "would not": "wouldn't",
        "should not": "shouldn't",
        "could not": "couldn't",
        "is not": "isn't",
        "are not": "aren't",
        "was not": "wasn't",
        "were not": "weren't",
        "has not": "hasn't",
        "have not": "haven't",
        "had not": "hadn't",
    }

    EN_OPENERS = (
        "In plain terms, ",
        "Put simply, ",
        "The short version is that ",
        "One way to look at it is this: ",
        "From a practical point of view, ",
        "A useful way to think about this is that ",
        "I would put it this way: ",
        "The way I understand it is that ",
    )

    EN_SOFTENERS = (
        "In practice, ",
        "For example, ",
        "In many cases, ",
        "At the same time, ",
        "What this means is that ",
        "To be fair, ",
        "More specifically, ",
    )

    EN_HEDGES = (
        "basically",
        "roughly",
        "in a sense",
        "most of the time",
    )

    EN_TYPO_REPLACEMENTS = (
        ("because", "becuase"),
        ("separate", "seperate"),
        ("receive", "recieve"),
        ("their", "thier"),
        ("the", "teh"),
    )

    RU_REPLACEMENTS = {
        "однако": "при этом",
        "Кроме того": "Также",
        "таким образом": "поэтому",
        "является": "считается",
    }

    ZH_REPLACEMENTS = {
        "此外": "另外",
        "因此": "所以",
        "然而": "不过",
        "重要": "关键",
        "使用": "采用",
    }

    def __init__(self, max_candidates: int = 48):
        self.max_candidates = max(1, max_candidates)

    def generate(self, text: str) -> List[Candidate]:
        original = self._clean_text(text)
        candidates = [Candidate(original, "original")]

        for method in (
            self._lexical_rewrite,
            self._contraction_rewrite,
            self._punctuation_rewrite,
            self._sentence_split_rewrite,
            self._sentence_flow_rewrite,
            self._light_humanize,
            self._opener_rewrites,
            self._soften_second_sentence,
            self._hedge_rewrites,
            self._parenthetical_rewrites,
            self._benign_typo_rewrites,
            self._hybrid_rewrites,
            self._stacked_rewrites,
        ):
            rewritten_items = method(original)
            if isinstance(rewritten_items, str):
                rewritten_items = [rewritten_items]
            for rewritten_item in rewritten_items:
                rewritten = self._clean_text(rewritten_item)
                if rewritten and rewritten != original:
                    candidates.append(Candidate(rewritten, method.__name__.lstrip("_")))

        return self._dedupe(candidates)[: self.max_candidates]

    def _lexical_rewrite(self, text: str) -> str:
        rewritten = text
        for src, dst in self._replacement_table(text).items():
            rewritten = re.sub(rf"\b{re.escape(src)}\b", dst, rewritten)
            rewritten = rewritten.replace(src, dst)
        return rewritten

    def _punctuation_rewrite(self, text: str) -> str:
        rewritten = text
        rewritten = re.sub(r"\s*;\s*", "; ", rewritten)
        rewritten = re.sub(r"\s*,\s*", ", ", rewritten)
        rewritten = re.sub(r"\s+\.", ".", rewritten)
        rewritten = re.sub(r"\s+([!?])", r"\1", rewritten)
        rewritten = re.sub(r"([.!?])\s+", r"\1 ", rewritten)
        rewritten = rewritten.replace(" ,", ",").replace(" .", ".")
        return rewritten

    def _contraction_rewrite(self, text: str) -> str:
        if self._has_cjk(text) or self._has_cyrillic(text):
            return text
        rewritten = text
        for src, dst in self.EN_CONTRACTIONS.items():
            rewritten = re.sub(rf"\b{re.escape(src)}\b", dst, rewritten)
        return rewritten

    def _sentence_split_rewrite(self, text: str) -> str:
        if self._has_cjk(text):
            return text.replace("，", "。", 1) if "，" in text[:240] else text
        if self._has_cyrillic(text):
            return re.sub(r",\s+(и|но|а)\s+", r". \1 ", text, count=1)

        rewritten = re.sub(r";\s+", ". ", text, count=1)

        def capitalize_joiner(match):
            return ". " + match.group(1).capitalize() + " "

        rewritten = re.sub(
            r",\s+(and|but|so)\s+",
            capitalize_joiner,
            rewritten,
            count=1,
            flags=re.IGNORECASE,
        )
        return rewritten

    def _sentence_flow_rewrite(self, text: str) -> str:
        sentences = self._split_sentences(text)
        if len(sentences) < 3:
            return text

        first, middle, last = sentences[0], sentences[1:-1], sentences[-1]
        if len(middle) >= 2:
            middle[0], middle[1] = middle[1], middle[0]
        return " ".join([first, *middle, last])

    def _light_humanize(self, text: str) -> str:
        if self._has_cjk(text):
            return self._prepend_once(text, "简单来说，")
        if self._has_cyrillic(text):
            return self._prepend_once(text, "Проще говоря, ")
        return self._prepend_once(text, "In simple terms, ")

    def _opener_rewrites(self, text: str) -> List[str]:
        if self._has_cjk(text):
            return [
                self._prepend_once(text, "换句话说，"),
                self._prepend_once(text, "从实际情况看，"),
            ]
        if self._has_cyrillic(text):
            return [
                self._prepend_once(text, "Если говорить проще, "),
                self._prepend_once(text, "На практике, "),
            ]
        return [self._prepend_once(text, opener) for opener in self.EN_OPENERS]

    def _soften_second_sentence(self, text: str) -> List[str]:
        sentences = self._split_sentences(text)
        if len(sentences) < 2:
            return [text]

        if self._has_cjk(text):
            prefixes = ("也就是说，", "实际来看，")
        elif self._has_cyrillic(text):
            prefixes = ("На практике, ", "Иными словами, ")
        else:
            prefixes = self.EN_SOFTENERS

        outputs = []
        for prefix in prefixes:
            updated = sentences[:]
            second = updated[1]
            if second.startswith("However,") and prefix.endswith(", "):
                second = "however, " + second[len("However,") :].lstrip()
            updated[1] = self._prepend_once(second, prefix)
            outputs.append(" ".join(updated))
        return outputs

    def _hedge_rewrites(self, text: str) -> List[str]:
        if self._has_cjk(text):
            return [
                self._insert_after_first_comma(text, "大体上"),
                self._insert_after_first_sentence(text, "一般来说，"),
            ]
        if self._has_cyrillic(text):
            return [
                self._insert_after_first_sentence(text, "В целом, "),
                self._insert_after_first_comma(text, "в целом"),
            ]
        return [
            self._insert_after_first_comma(text, hedge)
            for hedge in self.EN_HEDGES
        ] + [
            self._insert_after_first_sentence(text, "In practice, "),
            self._insert_after_first_sentence(text, "That is the main idea. "),
        ]

    def _parenthetical_rewrites(self, text: str) -> List[str]:
        sentences = self._split_sentences(text)
        if len(sentences) < 2 or self._has_cjk(text) or self._has_cyrillic(text):
            return [text]

        outputs = []
        for aside in ("in broad terms", "at least in the usual case", "as far as I can tell"):
            updated = sentences[:]
            updated[0] = self._add_parenthetical(updated[0], aside)
            outputs.append(" ".join(updated))
        return outputs

    def _benign_typo_rewrites(self, text: str) -> List[str]:
        if self._has_cjk(text) or self._has_cyrillic(text) or len(text) < 180:
            return [text]

        outputs = []
        for src, dst in self.EN_TYPO_REPLACEMENTS:
            typo = re.sub(rf"\b{re.escape(src)}\b", dst, text, count=1, flags=re.IGNORECASE)
            if typo != text:
                outputs.append(typo)
        return outputs or [text]

    def _hybrid_rewrites(self, text: str) -> List[str]:
        rewritten = self._lexical_rewrite(text)
        rewritten = self._contraction_rewrite(rewritten)
        rewritten = self._punctuation_rewrite(rewritten)
        rewritten = self._sentence_split_rewrite(rewritten)
        flow = self._sentence_flow_rewrite(rewritten)
        return [rewritten, flow]

    def _stacked_rewrites(self, text: str) -> List[str]:
        bases = self._hybrid_rewrites(text)
        outputs = []
        for base in bases:
            outputs.extend(self._opener_rewrites(base)[:4])
            outputs.extend(self._soften_second_sentence(base)[:4])
            outputs.extend(self._hedge_rewrites(base)[:4])
        return outputs

    def _replacement_table(self, text: str):
        if self._has_cjk(text):
            return self.ZH_REPLACEMENTS
        if self._has_cyrillic(text):
            return self.RU_REPLACEMENTS
        return self.EN_REPLACEMENTS

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", str(text).strip())

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        pieces = re.split(r"(?<=[.!?。！？])\s+", text.strip())
        return [piece.strip() for piece in pieces if piece.strip()]

    @staticmethod
    def _has_cjk(text: str) -> bool:
        return any("\u4e00" <= ch <= "\u9fff" for ch in text)

    @staticmethod
    def _has_cyrillic(text: str) -> bool:
        return any("\u0400" <= ch <= "\u04ff" for ch in text)

    @staticmethod
    def _prepend_once(text: str, prefix: str) -> str:
        if text.startswith(prefix):
            return text
        return prefix + text

    @staticmethod
    def _insert_after_first_sentence(text: str, insertion: str) -> str:
        sentences = HeuristicAttack._split_sentences(text)
        if len(sentences) < 2:
            return HeuristicAttack._prepend_once(text, insertion)
        return " ".join([sentences[0], insertion + sentences[1], *sentences[2:]])

    @staticmethod
    def _insert_after_first_comma(text: str, insertion: str) -> str:
        match = re.search(r",\s+", text)
        if not match or match.start() > 280:
            return HeuristicAttack._insert_after_first_sentence(text, insertion + ", ")
        return text[: match.end()] + insertion + ", " + text[match.end() :]

    @staticmethod
    def _add_parenthetical(sentence: str, aside: str) -> str:
        words = sentence.split()
        if len(words) < 12:
            return sentence
        insert_at = min(10, max(4, len(words) // 3))
        words.insert(insert_at, f"({aside})")
        return " ".join(words)

    @staticmethod
    def _dedupe(candidates: Iterable[Candidate]) -> List[Candidate]:
        seen = set()
        out = []
        for candidate in candidates:
            key = candidate.text
            if key in seen:
                continue
            seen.add(key)
            out.append(candidate)
        return out


def simple_similarity(left: str, right: str) -> float:
    try:
        from metrics import similarity

        return similarity(left, right)
    except ModuleNotFoundError:
        return _char_ngram_dice(left, right)


def _char_ngram_dice(left: str, right: str, n: int = 4) -> float:
    from collections import Counter

    left = str(left)
    right = str(right)
    if left == right:
        return 1.0

    def ngrams(text):
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        if len(normalized) <= n:
            return Counter([normalized]) if normalized else Counter()
        return Counter(normalized[idx : idx + n] for idx in range(len(normalized) - n + 1))

    left_counts = ngrams(left)
    right_counts = ngrams(right)
    if not left_counts and not right_counts:
        return 1.0
    if not left_counts or not right_counts:
        return 0.0
    overlap = sum((left_counts & right_counts).values())
    total = sum(left_counts.values()) + sum(right_counts.values())
    return 2.0 * overlap / total
