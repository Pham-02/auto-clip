"""End-to-end engine: transcript -> validated EDLs."""
from __future__ import annotations

from dataclasses import dataclass, field

from .builder import build_edl
from .candidates import generate_candidates, select_local
from .edl import EDL, SourceInfo
from .gemini_protocol import ParseResult, parse_response
from .models import ClipSelection, Word
from .presets import PresetConfig
from .refine import refine_selection
from .signals import detect_emphasis
from .transcript import build_sentences, clean_words, topic_boundaries
from .validator import ValidationReport, validate_edl


@dataclass
class ClipResult:
    edl: EDL
    report: ValidationReport


@dataclass
class EngineResult:
    clips: list[ClipResult] = field(default_factory=list)
    selection_source: str = "local"
    issues: list[str] = field(default_factory=list)


def run_engine(
    raw_words: list, source: SourceInfo, preset: PresetConfig, *, llm_response: str | None = None,
    energy: dict[int, float] | None = None, face_track: list[tuple[float, float, float]] | None = None,
    scene_cuts: list[float] | None = None,
) -> EngineResult:
    """`llm_response` is the raw Gemini output (None = Gemini unavailable -> local fallback)."""
    words: list[Word] = clean_words(raw_words)
    res = EngineResult()
    if not words:
        res.issues.append("empty transcript")
        return res
    sentences = build_sentences(words)
    topics = set(topic_boundaries(sentences))
    n = preset.target_clip_count

    selections: list[ClipSelection] = []
    if llm_response is not None:
        parsed: ParseResult = parse_response(llm_response, sentences, n,
                                             hard_min=preset.min_duration - 5, hard_max=preset.max_duration + 10)
        res.issues += [f"gemini: {i}" for i in parsed.issues]
        selections = parsed.clips
        if selections:
            res.selection_source = "gemini"
    if len(selections) < n:
        cands = generate_candidates(sentences, words, preset=preset.preset_type, min_dur=preset.min_duration,
                                    max_dur=preset.max_duration, topic_starts=topics, energy=energy,
                                    target=preset.target_duration)
        used = [(s.start, s.end) for c in selections for s in [sentences[c.first_sentence]]]
        taken = [(sentences[c.first_sentence].start, sentences[c.last_sentence].end) for c in selections]
        cands = [c for c in cands if all(c.end + 2 <= a or c.start >= b + 2 for a, b in taken)]
        fill = select_local(cands, sentences, n - len(selections))
        if fill:
            res.issues.append(f"local scorer supplied {len(fill)} clip(s)" if selections else "gemini unavailable or invalid: local fallback used")
        selections = sorted(selections + fill, key=lambda c: c.first_sentence)
        if not res.selection_source == "gemini":
            res.selection_source = "local"

    emphasis = detect_emphasis(words, sentences, energy)
    for sel in selections:
        clip = refine_selection(sel, sentences, words, source.duration, hard_min=max(preset.min_duration - 10, 10),
                                hard_max=preset.max_duration + 10)
        edl = build_edl(clip, words, source, preset, emphasis=emphasis, face_track=face_track, scene_cuts=scene_cuts)
        res.clips.append(ClipResult(edl=edl, report=validate_edl(edl, words)))
    return res
