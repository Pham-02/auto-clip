import copy

import pytest

from autoclip_worker.engine.builder import build_edl
from autoclip_worker.engine.candidates import generate_candidates, select_local
from autoclip_worker.engine.edl import EDL, CameraKeyframe, Region
from autoclip_worker.engine.presets import default_preset
from autoclip_worker.engine.refine import refine_selection
from autoclip_worker.engine.signals import detect_emphasis
from autoclip_worker.engine.validator import validate_edl


@pytest.fixture(scope="module")
def clip(words, sentences, source):
    sel = select_local(generate_candidates(sentences, words), sentences, 3)[1]
    return refine_selection(sel, sentences, words, source.duration)


def face_track(clip):
    # slow drift left->right with jitter, in source time
    n = int((clip.end - clip.start) * 5)
    return [(clip.start + i / 5, 0.45 + 0.1 * i / n + (0.004 if i % 2 else -0.004), 0.42) for i in range(n)]


def make(clip, words, sentences, source, preset="talking_head", **kw):
    p = default_preset(preset)
    emp = detect_emphasis(words, sentences, {i: 2.0 for i in range(700)})
    return build_edl(clip, words, source, p, emphasis=emp, **kw), p


def test_talking_head_with_face_track_is_valid(clip, words, sentences, source):
    edl, _ = make(clip, words, sentences, source, face_track=face_track(clip))
    rep = validate_edl(edl, words)
    assert rep.ok, rep.errors
    assert edl.camera.mode == "face_track" and len(edl.camera.keyframes) > 5
    assert max(k.zoom for k in edl.camera.keyframes) <= 1.08 + 1e-6
    assert EDL.model_validate_json(edl.model_dump_json()) == edl  # round-trips


def test_talking_head_without_face_track_records_fallback(clip, words, sentences, source):
    edl, _ = make(clip, words, sentences, source)
    assert validate_edl(edl, words).ok
    assert edl.camera.mode == "static_center" and any("no face track" in n for n in edl.clip.notes)


def test_gaming_split_layout(clip, words, sentences, source):
    edl, p = make(clip, words, sentences, source, preset="gaming")
    rep = validate_edl(edl, words)
    assert rep.ok, rep.errors
    assert edl.layout.type == "split_vertical" and edl.layout.facecam_region == p.facecam_region
    assert edl.caption_style.active_color == "#39FF14"
    g = edl.layout.gameplay_region
    assert g.h == 1.0 and 0 <= g.x and g.x + g.w <= 1.0


def test_vlog_snaps_to_scene_cut_without_cutting_speech(clip, words, sentences, source):
    cut = clip.start - 0.05  # within the padded silence before the first word
    edl, _ = make(clip, words, sentences, source, preset="vlog", scene_cuts=[cut, clip.start + 20])
    assert validate_edl(edl, words).ok
    assert edl.segments[0].src_in == pytest.approx(cut) and any("snapped" in n for n in edl.clip.notes)
    assert any(abs(c - 20) < 3 for c in edl.scene_cuts)  # mid-clip cut mapped to output time


def test_timeline_and_captions_consistent(clip, words, sentences, source):
    edl, _ = make(clip, words, sentences, source)
    assert edl.segments[0].out_in == 0
    for a, b in zip(edl.segments, edl.segments[1:]):
        assert b.out_in == pytest.approx(a.out_out, abs=1e-3)
    assert edl.captions[0].out_start >= 0 and edl.captions[-1].out_end <= edl.output_duration + 1e-3
    assert edl.output_duration == pytest.approx(clip.duration - sum(r.src_end - r.src_start for r in edl.removed_silences), abs=0.02)


@pytest.mark.parametrize("mutate,needle", [
    (lambda e, w: e.segments.__setitem__(1, e.segments[1].model_copy(update={"out_in": e.segments[1].out_in + 1})), "not contiguous"),
    (lambda e, w: setattr(e.captions[-1], "out_end", e.output_duration + 5), "after output end"),
    (lambda e, w: setattr(e.captions[3], "out_start", e.captions[2].out_start), "overlaps previous caption"),
    (lambda e, w: setattr(e.caption_style, "position_y", 0.97), "safe zone"),
    (lambda e, w: setattr(e.output, "width", 1080 - 8), "not 9:16"),
    (lambda e, w: e.camera.keyframes.append(CameraKeyframe(t=e.output_duration, cx=0.0, cy=0.5)), "leaves the source frame"),
    (lambda e, w: setattr(e.segments[-1], "src_out", e.source.duration + 5), "beyond source duration"),
    (lambda e, w: e.segments.__setitem__(0, e.segments[0].model_copy(update={"src_in": w[10].start + 0.1, "src_out": e.segments[0].src_out})), "inside word"),
])
def test_validator_catches_corruption(clip, words, sentences, source, mutate, needle):
    edl, _ = make(clip, words, sentences, source, face_track=face_track(clip))
    assert edl.removed_silences, "fixture clip should contain compressible pauses"
    bad = copy.deepcopy(edl)
    mutate(bad, words)
    rep = validate_edl(bad, words)
    assert not rep.ok and any(needle in e for e in rep.errors), rep.errors


def test_validator_catches_cut_through_a_word(clip, words, sentences, source):
    edl, _ = make(clip, words, sentences, source)
    bad = copy.deepcopy(edl)
    w = next(w for w in words if w.start > bad.removed_silences[0].src_start - 3 and w.end < bad.removed_silences[0].src_start)
    bad.removed_silences[0].src_start = w.start + 0.05  # now eats part of a spoken word
    rep = validate_edl(bad, words)
    assert any("overlaps word" in e for e in rep.errors)


def test_split_layout_requires_regions_and_region_bounds():
    with pytest.raises(ValueError):
        Region(x=0.9, y=0, w=0.3, h=0.3)
