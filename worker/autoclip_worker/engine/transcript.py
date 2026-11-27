"""Words -> sentences, pauses and topic boundaries."""
from __future__ import annotations

import re
from typing import Iterable

from .models import Sentence, Word

TERMINAL = (".", "!", "?", "…")
_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "vs.", "st.", "jr.", "sr.", "e.g.", "i.e."}
_ACRONYM = re.compile(r"^(?:[A-Za-z]\.){2,}$")
_STOP = set(
    "a an the and or but if so of to in on at for with as by from is are was were be been it its this that "
    "these those i you he she we they my your our their me him her us them do does did have has had not no "
    "just very really like um uh yeah okay oh what which who how why when where there here than then also".split()
)


def clean_words(raw: Iterable[Word | dict]) -> list[Word]:
    """Normalise ASR output: strip text, drop empties, sort, remove overlaps."""
    words = [w if isinstance(w, Word) else Word(**w) for w in raw]
    words = [Word(text=w.text.strip(), start=max(0.0, w.start), end=max(0.0, w.end)) for w in words]
    words = sorted((w for w in words if w.text), key=lambda w: (w.start, w.end))
    for a, b in zip(words, words[1:]):
        if a.end > b.start:
            a.end = max(a.start, b.start)
    return words


def ends_sentence(text: str) -> bool:
    t = text.rstrip("\"')]}”’")
    if not t.endswith(TERMINAL):
        return False
    low = t.lower()
    if low in _ABBREV or _ACRONYM.match(t):
        return False
    return True


def build_sentences(words: list[Word], max_gap: float = 1.0, max_words: int = 60) -> list[Sentence]:
    sentences: list[Sentence] = []
    first = 0
    for i, w in enumerate(words):
        last = i == len(words) - 1
        gap = float("inf") if last else words[i + 1].start - w.end
        too_long = (i - first + 1) >= max_words
        if last or ends_sentence(w.text) or gap >= max_gap or too_long:
            chunk = words[first : i + 1]
            sentences.append(
                Sentence(
                    index=len(sentences),
                    text=" ".join(x.text for x in chunk),
                    start=chunk[0].start,
                    end=chunk[-1].end,
                    first_word=first,
                    last_word=i,
                )
            )
            first = i + 1
    return sentences


def gap_after(words: list[Word], i: int) -> float:
    return float("inf") if i >= len(words) - 1 else words[i + 1].start - words[i].end


def find_pauses(words: list[Word], min_gap: float = 0.3) -> list[tuple[int, float, float]]:
    """(index of word before the pause, pause start, pause end)."""
    out = []
    for i in range(len(words) - 1):
        if words[i + 1].start - words[i].end >= min_gap:
            out.append((i, words[i].end, words[i + 1].start))
    return out


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9']+", text.lower())
    return {t for t in toks if t not in _STOP and len(t) > 2}


def topic_boundaries(sentences: list[Sentence], window: int = 4, sensitivity: float = 0.5) -> list[int]:
    """Lexical-cohesion topic segmentation (TextTiling-lite).

    Returns sentence indices that START a new topic. Cohesion at a gap is the Jaccard
    similarity of content words in the `window` sentences before vs after it; local minima
    deeper than (mean - sensitivity * std) of all gaps are boundaries (relative, so it adapts to
    each video's vocabulary instead of relying on a fixed cutoff).
    """
    n = len(sentences)
    if n < 2 * window:
        return []
    toks = [content_tokens(s.text) for s in sentences]
    sims: dict[int, float] = {}
    for g in range(window, n - window + 1):
        left = set().union(*toks[g - window : g])
        right = set().union(*toks[g : g + window])
        union = left | right
        sims[g] = len(left & right) / len(union) if union else 0.0
    vals = list(sims.values())
    mean = sum(vals) / len(vals)
    std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    threshold = mean - sensitivity * std
    bounds = []
    for g, s in sims.items():
        if s < threshold and s <= sims.get(g - 1, 1.0) and s <= sims.get(g + 1, 1.0):
            if not bounds or g - bounds[-1] >= window:
                bounds.append(g)
    return bounds
