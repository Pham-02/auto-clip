"""EDL validation. Runs before any rendering; errors block the render."""
from __future__ import annotations

from dataclasses import dataclass, field

from .camera import clamp_center, crop_size_norm
from .edl import EDL
from .models import Word

TOL = 2e-3  # seconds


@dataclass
class ValidationLimits:
    min_duration: float = 10.0
    max_duration: float = 75.0
    warn_min: float = 20.0
    warn_max: float = 70.0
    max_zoom_events_gap: float = 4.0  # warn if punch-ins are closer than this
    cut_word_eps: float = 0.02


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_edl(edl: EDL, words: list[Word] | None = None, limits: ValidationLimits | None = None) -> ValidationReport:
    lim = limits or ValidationLimits()
    r = ValidationReport()
    err, warn = r.errors.append, r.warnings.append
    src = edl.source

    # --- segments & timeline mapping ---------------------------------------------------
    if not edl.segments:
        err("no segments")
        return r
    prev_src_out, prev_out_out = -1.0, 0.0
    for i, s in enumerate(edl.segments):
        if s.src_out <= s.src_in:
            err(f"segment {i}: src_out <= src_in")
        if s.src_out > src.duration + TOL:
            err(f"segment {i}: src_out {s.src_out:.3f} beyond source duration {src.duration:.3f}")
        if s.src_in < prev_src_out - TOL:
            err(f"segment {i}: overlaps or precedes previous segment in source time")
        if abs(s.out_in - prev_out_out) > TOL:
            err(f"segment {i}: output timeline not contiguous (expected {prev_out_out:.3f}, got {s.out_in:.3f})")
        if abs((s.out_out - s.out_in) - (s.src_out - s.src_in)) > TOL:
            err(f"segment {i}: output duration differs from source duration")
        prev_src_out, prev_out_out = s.src_out, s.out_out
    total = edl.output_duration

    # --- duration limits ---------------------------------------------------------------
    if total < lim.min_duration:
        err(f"output duration {total:.1f}s below minimum {lim.min_duration:.0f}s")
    if total > lim.max_duration:
        err(f"output duration {total:.1f}s above maximum {lim.max_duration:.0f}s")
    if lim.min_duration <= total < lim.warn_min or lim.warn_max < total <= lim.max_duration:
        warn(f"output duration {total:.1f}s outside preferred {lim.warn_min:.0f}-{lim.warn_max:.0f}s")

    # --- removed silences: ordered, inside gaps between segments ------------------------
    for i, rs in enumerate(edl.removed_silences):
        if rs.src_end <= rs.src_start:
            err(f"removed silence {i}: empty or inverted")

    # --- cuts must never touch speech ----------------------------------------------------
    if words:
        bounds = [t for s in edl.segments for t in (s.src_in, s.src_out)]
        spans = [(rs.src_start, rs.src_end) for rs in edl.removed_silences]
        for w in words:
            for a, b in spans:
                if w.start < b - lim.cut_word_eps and w.end > a + lim.cut_word_eps:
                    err(f"removed silence {a:.2f}-{b:.2f}s overlaps word {w.text!r} ({w.start:.2f}-{w.end:.2f}s)")
            for t in bounds:
                if w.start + lim.cut_word_eps < t < w.end - lim.cut_word_eps:
                    err(f"segment boundary {t:.2f}s falls inside word {w.text!r} ({w.start:.2f}-{w.end:.2f}s)")

    # --- captions -------------------------------------------------------------------------
    prev_end = 0.0
    for i, c in enumerate(edl.captions):
        if c.out_end <= c.out_start:
            err(f"caption {i} ({c.text!r}): end <= start")
        if c.out_end > total + TOL:
            err(f"caption {i} ({c.text!r}): ends at {c.out_end:.2f}s after output end {total:.2f}s")
        if c.out_start < prev_end - TOL:
            err(f"caption {i} ({c.text!r}): overlaps previous caption")
        prev_end = max(prev_end, c.out_end)
    if not edl.captions:
        warn("no captions")

    # --- caption position inside the platform safe zone ------------------------------------
    H = edl.output.height
    st, sz = edl.caption_style, edl.layout.safe_zone
    block_h = st.max_lines * st.size_px * 1.25 + 2 * st.outline_px
    top, bottom = st.position_y * H - block_h / 2, st.position_y * H + block_h / 2
    if top < sz.top * H or bottom > (1 - sz.bottom) * H:
        err(f"caption block y={top:.0f}-{bottom:.0f}px outside safe zone {sz.top * H:.0f}-{(1 - sz.bottom) * H:.0f}px")

    # --- camera ----------------------------------------------------------------------------
    if edl.layout.type == "single":
        prev_t = -1.0
        for i, k in enumerate(edl.camera.keyframes):
            if k.t > total + TOL:
                err(f"camera keyframe {i}: t={k.t:.2f}s beyond output end")
            if k.t < prev_t:
                err(f"camera keyframe {i}: not in ascending time order")
            prev_t = k.t
            nw, nh = crop_size_norm(src.width, src.height, k.zoom)
            cx, cy = clamp_center(k.cx, k.cy, k.zoom, src.width, src.height)
            if abs(cx - k.cx) > 1e-4 or abs(cy - k.cy) > 1e-4:
                err(f"camera keyframe {i}: crop window leaves the source frame (cx={k.cx:.3f}, cy={k.cy:.3f}, zoom={k.zoom:.2f})")
        ups = [b.t for a, b in zip(edl.camera.keyframes, edl.camera.keyframes[1:]) if b.zoom - a.zoom >= 0.05]
        if any(b - a < lim.max_zoom_events_gap for a, b in zip(ups, ups[1:])):
            warn("zoom punch-ins are closer together than recommended")
        if edl.camera.mode == "face_track" and not edl.camera.keyframes:
            err("face_track camera has no keyframes")
    else:
        if edl.layout.facecam_region is None:
            err("split_vertical layout requires facecam_region")
        if edl.layout.gameplay_region is None:
            err("split_vertical layout requires gameplay_region")

    # --- transitions / scene cuts -------------------------------------------------------------
    for i, t in enumerate(edl.transitions):
        if t.out_time > total + TOL:
            err(f"transition {i}: beyond output end")
    for c in edl.scene_cuts:
        if not (0 <= c <= total + TOL):
            err(f"scene cut at {c:.2f}s outside output")

    # --- watermark / output / audio -----------------------------------------------------------
    if edl.watermark and edl.watermark.anchor in ("top_left", "top_right") and edl.watermark.margin * H < sz.top * H:
        warn("top watermark may sit under platform UI; increase margin or use a bottom anchor")
    o = edl.output
    if o.width * 16 != o.height * 9:
        err(f"output {o.width}x{o.height} is not 9:16")
    if o.codec != "libx264" or o.audio_codec != "aac":
        warn("non-default codecs: QA assumes libx264/aac")
    return r
