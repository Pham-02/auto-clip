"""Candidate generation and the deterministic local scorer.

Candidates are always sentence-aligned windows, so a candidate can never start or end
mid-sentence. The same code is the fallback selector when Gemini is unavailable.
"""
from __future__ import annotations

import re

from .models import Candidate, ClipSelection, Sentence, Word
from .transcript import gap_after

HOOK_WORDS = {
    "never", "secret", "mistake", "mistakes", "biggest", "worst", "best", "why", "how", "nobody", "truth",
    "actually", "stop", "wrong", "crazy", "insane", "shocking", "surprising", "problem", "heres", "here's",
    "imagine", "dont", "don't", "everyone", "most", "only", "first", "changed", "learned", "realized",
}
FILLER_STARTS = {"so", "um", "uh", "okay", "ok", "alright", "hi", "hello", "hey", "welcome", "well", "yeah", "right"}
DANGLING = {"and", "but", "because", "which", "also", "then", "or", "though", "however"}
PRONOUN_STARTS = {"it", "they", "he", "she", "those", "these", "that", "them"}

# Per-preset scoring weights. Gaming leans on audio reactions, vlog on topic coherence.
WEIGHTS = {
    "talking_head": dict(hook=0.30, closure=0.20, duration=0.12, density=0.10, energy=0.08, coherence=0.20),
    "gaming": dict(hook=0.18, closure=0.12, duration=0.10, density=0.10, energy=0.35, coherence=0.15),
    "vlog": dict(hook=0.22, closure=0.20, duration=0.12, density=0.08, energy=0.08, coherence=0.30),
}


def _first_token(text: str) -> str:
    m = re.match(r"[^\w']*([\w']+)", text.lower())
    return m.group(1) if m else ""


def hook_score(s: Sentence) -> float:
    toks = set(re.findall(r"[\w']+", s.text.lower()))
    n = len(s.text.split())
    score = 0.0
    if s.text.rstrip().endswith("?"):
        score += 0.35
    if re.search(r"\d", s.text):
        score += 0.15
    if toks & HOOK_WORDS:
        score += 0.30
    if 5 <= n <= 22:
        score += 0.20
    return min(score, 1.0)


def _energy_mean(energy: dict[int, float] | None, start: float, end: float) -> float:
    if not energy:
        return 0.5
    vals = [energy.get(t, 0.0) for t in range(int(start), int(end) + 1)]
    mean = sum(vals) / len(vals)
    return max(0.0, min(1.0, (mean + 1.0) / 3.0))


def score_candidate(
    sentences: list[Sentence],
    words: list[Word],
    i: int,
    j: int,
    *,
    preset: str = "talking_head",
    topic_starts: set[int] | None = None,
    energy: dict[int, float] | None = None,
    target: float = 45.0,
) -> Candidate:
    first, last = sentences[i], sentences[j]
    start, end = first.start, last.end
    dur = end - start
    w = WEIGHTS[preset]
    topic_starts = topic_starts or set()

    hook = hook_score(first)
    ftok = _first_token(first.text)
    filler = 1.0 if (ftok in FILLER_STARTS and len(first.text.split()) <= 8) else 0.0
    dangling = 1.0 if ftok in DANGLING else (0.5 if ftok in PRONOUN_STARTS else 0.0)

    pause = min(gap_after(words, last.last_word), 0.8)
    closure = 0.6 * (pause / 0.8) + 0.2 * (1.0 if last.text.rstrip().endswith((".", "!", "?")) else 0.0)
    closure += 0.2 if len(last.text.split()) >= 4 else 0.0

    wps = sum(s.last_word - s.first_word + 1 for s in sentences[i : j + 1]) / max(dur, 1e-6)
    if 2.0 <= wps <= 3.5:
        density = 1.0
    elif wps < 2.0:
        density = max(0.0, (wps - 0.8) / 1.2)
    else:
        density = max(0.0, (5.0 - wps) / 1.5)

    dur_fit = max(0.0, 1.0 - abs(dur - target) / 30.0)
    internal = sum(1 for k in range(i + 1, j + 1) if k in topic_starts)
    coherence = max(0.0, 1.0 - 0.5 * internal) + (0.2 if i in topic_starts else 0.0)
    coherence = min(coherence, 1.0)
    en = _energy_mean(energy, start, end)

    raw = (
        w["hook"] * hook
        + w["closure"] * min(closure, 1.0)
        + w["duration"] * dur_fit
        + w["density"] * density
        + w["energy"] * en
        + w["coherence"] * coherence
        - 0.35 * filler
        - 0.20 * dangling
    )
    return Candidate(
        first_sentence=i,
        last_sentence=j,
        start=start,
        end=end,
        score=round(max(0.0, min(1.0, raw)) * 100, 2),
        components=dict(
            hook=hook, closure=min(closure, 1.0), duration=dur_fit, density=density, energy=en,
            coherence=coherence, filler_intro=filler, dangling=dangling,
        ),
    )


def generate_candidates(
    sentences: list[Sentence],
    words: list[Word],
    *,
    preset: str = "talking_head",
    min_dur: float = 30.0,
    max_dur: float = 60.0,
    topic_starts: set[int] | None = None,
    energy: dict[int, float] | None = None,
    target: float = 45.0,
) -> list[Candidate]:
    """All sentence-aligned windows within [min_dur, max_dur]. Relaxes min_dur for short sources."""
    for lo in (min_dur, 20.0, 12.0):
        lo = min(lo, min_dur)
        out: list[Candidate] = []
        for i in range(len(sentences)):
            for j in range(i, len(sentences)):
                dur = sentences[j].end - sentences[i].start
                if dur > max_dur:
                    break
                if dur >= lo:
                    out.append(
                        score_candidate(sentences, words, i, j, preset=preset,
                                        topic_starts=topic_starts, energy=energy, target=target)
                    )
        if out:
            return out
    return []


def select_local(candidates: list[Candidate], sentences: list[Sentence], n: int, min_gap: float = 2.0) -> list[ClipSelection]:
    """Greedy top-N non-overlapping selection."""
    chosen: list[Candidate] = []
    for c in sorted(candidates, key=lambda c: (-c.score, c.start)):
        if all(c.end + min_gap <= o.start or c.start >= o.end + min_gap for o in chosen):
            chosen.append(c)
            if len(chosen) == n:
                break
    out = []
    for c in sorted(chosen, key=lambda c: c.start):
        text = sentences[c.first_sentence].text
        title = text if len(text) <= 70 else text[:67].rsplit(" ", 1)[0] + "..."
        strong = sorted(
            ((k, v) for k, v in c.components.items() if k in ("hook", "closure", "energy", "coherence")),
            key=lambda kv: -kv[1],
        )[:2]
        out.append(
            ClipSelection(
                first_sentence=c.first_sentence, last_sentence=c.last_sentence, title=title,
                reason="Local scorer: strongest on " + " and ".join(k for k, _ in strong) + ".",
                score=c.score, source="local",
            )
        )
    return out
