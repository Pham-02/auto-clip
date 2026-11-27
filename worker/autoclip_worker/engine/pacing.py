"""Pause compression. Cuts are made ONLY inside silence, with a safety margin around every word."""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import Word


@dataclass
class Removed:
    src_start: float
    src_end: float
    kept: float


@dataclass
class PacingPlan:
    segments: list[tuple[float, float]]
    removed: list[Removed] = field(default_factory=list)


def words_in_range(words: list[Word], start: float, end: float, eps: float = 1e-6) -> list[tuple[int, Word]]:
    return [(i, w) for i, w in enumerate(words) if w.start >= start - eps and w.end <= end + eps]


def plan_pacing(
    clip_words: list[Word], start: float, end: float, *, pause_threshold: float = 0.7,
    keep_pause: float = 0.3, min_margin: float = 0.10,
) -> PacingPlan:
    """Compress pauses >= pause_threshold down to ~keep_pause. Pauses shorter than that are untouched.

    The cut leaves max(keep_pause/2, min_margin) of silence on each side, so Whisper's
    ~50-100 ms timestamp jitter cannot clip a word. (Phase 3 additionally snaps the cut to the
    quietest audio sample inside the removed gap.)
    """
    side = max(keep_pause / 2, min_margin)
    removed: list[Removed] = []
    for a, b in zip(clip_words, clip_words[1:]):
        gap = b.start - a.end
        if gap < pause_threshold:
            continue
        cut_a, cut_b = a.end + side, b.start - side
        if cut_b - cut_a < 0.05:
            continue
        removed.append(Removed(round(cut_a, 3), round(cut_b, 3), round(gap - (cut_b - cut_a), 3)))
    segs: list[tuple[float, float]] = []
    cursor = start
    for r in removed:
        segs.append((round(cursor, 3), r.src_start))
        cursor = r.src_end
    segs.append((round(cursor, 3), round(end, 3)))
    return PacingPlan(segments=segs, removed=removed)


class TimelineMap:
    """Source time <-> output time for a list of kept source segments."""

    def __init__(self, segments: list[tuple[float, float]]):
        self.segments = segments
        self.starts: list[float] = []
        acc = 0.0
        for a, b in segments:
            self.starts.append(round(acc, 3))
            acc += round(b - a, 3)
        self.total = round(acc, 3)

    def src_to_out(self, t: float) -> float:
        out = 0.0
        for (a, b), o in zip(self.segments, self.starts):
            if t <= a:
                return o  # inside a removed gap: snap to the next kept boundary
            if t <= b:
                return round(o + (t - a), 3)
            out = o + (b - a)
        return round(out, 3)

    def contains(self, t: float) -> bool:
        return any(a <= t <= b for a, b in self.segments)
