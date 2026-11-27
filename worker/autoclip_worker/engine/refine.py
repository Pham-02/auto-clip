"""Boundary refinement: selection (sentence indices) -> exact, word-safe source times."""
from __future__ import annotations

from .candidates import DANGLING, FILLER_STARTS, _first_token
from .models import ClipSelection, RefinedClip, Sentence, Word
from .transcript import ends_sentence


def refine_selection(
    sel: ClipSelection, sentences: list[Sentence], words: list[Word], source_duration: float, *,
    hard_min: float = 20.0, hard_max: float = 70.0, pre_pad: float = 0.15, post_pad: float = 0.25,
) -> RefinedClip:
    a, b = sel.first_sentence, sel.last_sentence
    notes: list[str] = []
    trimmed: list[int] = []

    def span(x: int, y: int) -> float:
        return sentences[y].end - sentences[x].start

    # 1. Drop short filler-only openers ("So, um, hi everyone.") while the clip stays long enough.
    while a < b and _first_token(sentences[a].text) in FILLER_STARTS and len(sentences[a].text.split()) <= 6 \
            and span(a + 1, b) >= hard_min:
        trimmed.append(a)
        a += 1
    if trimmed:
        notes.append(f"trimmed {len(trimmed)} filler intro sentence(s)")

    # 2. Never open on a dangling connective if the next sentence stands alone.
    if a < b and _first_token(sentences[a].text) in DANGLING and span(a + 1, b) >= hard_min:
        trimmed.append(a)
        a += 1
        notes.append("dropped dangling opener")

    # 3. Finish incomplete thoughts (forced splits / unpunctuated ASR) if the budget allows.
    while not ends_sentence(sentences[b].text) and b + 1 < len(sentences) and span(a, b + 1) <= hard_max:
        b += 1
        notes.append("extended to complete thought")

    first_w, last_w = words[sentences[a].first_word], words[sentences[b].last_word]
    prev_end = words[sentences[a].first_word - 1].end if sentences[a].first_word > 0 else 0.0
    next_start = words[sentences[b].last_word + 1].start if sentences[b].last_word + 1 < len(words) else source_duration
    # Pad, but never more than halfway into the silence next to a neighbouring word.
    start = max(first_w.start - pre_pad, (prev_end + first_w.start) / 2)
    end = min(last_w.end + post_pad, (last_w.end + next_start) / 2 if next_start < source_duration else last_w.end + post_pad)
    start, end = max(0.0, start), min(source_duration, end)
    return RefinedClip(selection=sel, first_sentence=a, last_sentence=b, start=round(start, 3),
                       end=round(end, 3), trimmed_sentences=trimmed, notes=notes)


def snap_to_scene_cuts(
    start: float, end: float, words: list[Word], cuts: list[float], tol: float = 0.6
) -> tuple[float, float, list[str]]:
    """Vlog/tutorial: start/end on a nearby scene cut, but only if the cut lies in the silence
    next to the first/last word (never inside speech)."""
    notes: list[str] = []
    inside = [w for w in words if w.start >= start - 1e-6 and w.end <= end + 1e-6]
    if not inside or not cuts:
        return start, end, notes
    fi, li = words.index(inside[0]), words.index(inside[-1])
    prev_end = words[fi - 1].end if fi > 0 else 0.0
    next_start = words[li + 1].start if li + 1 < len(words) else float("inf")
    c = min((c for c in cuts if abs(c - start) <= tol and prev_end <= c <= inside[0].start), key=lambda c: abs(c - start), default=None)
    if c is not None and c != start:
        start = c
        notes.append(f"start snapped to scene cut at {c:.2f}s")
    c = min((c for c in cuts if abs(c - end) <= tol and inside[-1].end <= c <= next_start), key=lambda c: abs(c - end), default=None)
    if c is not None and c != end:
        end = c
        notes.append(f"end snapped to scene cut at {c:.2f}s")
    return start, end, notes
