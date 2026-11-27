"""Sentence-index protocol for LLM clip selection.

The model never sees or returns raw timestamps it must be trusted on: it picks sentence
indices, and code maps those to word boundaries. Everything returned is validated.
Network calls live in the worker (Phase 2); this module is pure.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .models import Candidate, ClipSelection, Sentence

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sentence": {"type": "integer"},
                    "end_sentence": {"type": "integer"},
                    "title": {"type": "string"},
                    "reason": {"type": "string"},
                    "score": {"type": "number"},
                },
                "required": ["start_sentence", "end_sentence", "title", "reason", "score"],
            },
        }
    },
    "required": ["clips"],
}

SYSTEM_PROMPT = """You are a senior short-form video editor choosing clips from a transcript.
Choose clips that: open with a compelling hook; make sense without the rest of the video; have a
clear beginning, middle and end; skip greetings and throat-clearing; never start or end on an
incomplete thought; have strong retention potential. Do not pick clips by keywords alone.
Respond ONLY with JSON matching the schema. Refer to sentences ONLY by their [index]."""


def format_transcript(sentences: list[Sentence]) -> str:
    return "\n".join(f"[{s.index}] ({s.start:.1f}-{s.end:.1f}s) {s.text}" for s in sentences)


def build_prompt(
    sentences: list[Sentence], n: int, min_dur: float = 30.0, max_dur: float = 60.0,
    preset: str = "talking_head", hints: list[Candidate] | None = None,
) -> str:
    parts = [
        f"Select {n} non-overlapping clips, each {min_dur:.0f}-{max_dur:.0f} seconds long "
        f"(preset: {preset}). Duration = end of last sentence - start of first sentence.",
        "Return start_sentence and end_sentence as inclusive sentence indices, a short title (max 70 chars), "
        "a one-sentence reason, and an engagement score from 0 to 100.",
    ]
    if hints:
        top = ", ".join(f"[{h.first_sentence}-{h.last_sentence}]" for h in hints[:10])
        parts.append(f"Optional hints from a heuristic pre-scorer (you may ignore them): {top}")
    parts.append("TRANSCRIPT:\n" + format_transcript(sentences))
    return "\n\n".join(parts)


@dataclass
class ParseResult:
    clips: list[ClipSelection] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _extract_json(raw: str):
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def parse_response(
    raw: str, sentences: list[Sentence], n: int, *, hard_min: float = 25.0, hard_max: float = 70.0,
    min_gap: float = 0.0,
) -> ParseResult:
    """Validate an LLM response. Invalid clips are dropped with a recorded reason, never fixed silently."""
    res = ParseResult()
    try:
        data = _extract_json(raw)
    except (json.JSONDecodeError, ValueError) as e:
        res.issues.append(f"unparseable JSON: {e}")
        return res
    items = data.get("clips") if isinstance(data, dict) else data
    if not isinstance(items, list):
        res.issues.append("response has no 'clips' list")
        return res

    def key(it):
        try:
            return -float(it.get("score", 0))
        except (TypeError, ValueError, AttributeError):
            return 0.0

    accepted: list[tuple[float, float]] = []
    for k, it in enumerate(sorted((x for x in items if isinstance(x, dict)), key=key)):
        tag = f"clip {k}"
        try:
            a, b = int(it["start_sentence"]), int(it["end_sentence"])
        except (KeyError, TypeError, ValueError):
            res.issues.append(f"{tag}: missing/invalid sentence indices")
            continue
        if not (0 <= a <= b < len(sentences)):
            res.issues.append(f"{tag}: indices [{a},{b}] out of range 0..{len(sentences) - 1}")
            continue
        start, end = sentences[a].start, sentences[b].end
        dur = end - start
        if not (hard_min <= dur <= hard_max):
            res.issues.append(f"{tag}: duration {dur:.1f}s outside {hard_min:.0f}-{hard_max:.0f}s")
            continue
        if any(not (end + min_gap <= s or start >= e + min_gap) for s, e in accepted):
            res.issues.append(f"{tag}: overlaps an already accepted clip")
            continue
        try:
            score = max(0.0, min(100.0, float(it.get("score", 50))))
        except (TypeError, ValueError):
            score = 50.0
        title = str(it.get("title") or sentences[a].text).strip()[:80]
        reason = str(it.get("reason") or "").strip()[:300]
        accepted.append((start, end))
        res.clips.append(ClipSelection(first_sentence=a, last_sentence=b, title=title, reason=reason,
                                       score=score, source="gemini"))
        if len(res.clips) == n:
            break
    res.clips.sort(key=lambda c: c.first_sentence)
    return res
