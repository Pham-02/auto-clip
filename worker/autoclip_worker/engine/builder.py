"""RefinedClip + preset -> EDL. Preset-specific editing strategy lives here."""
from __future__ import annotations

from .camera import clamp_center, decimate, lerp_series, plan_zoom_events, smooth_track
from .edl import (EDL, Camera, CameraKeyframe, CaptionWord, ClipMeta, Layout, Region, RemovedSilence,
                  Segment, SourceInfo)
from .models import RefinedClip, Word
from .pacing import TimelineMap, plan_pacing, words_in_range
from .presets import PresetConfig
from .refine import snap_to_scene_cuts


def _gameplay_region(src: SourceInfo, preset: PresetConfig) -> Region:
    """Centre crop of the source sized to fill the lower (non-facecam) part of the 9:16 frame."""
    if preset.gameplay_region:
        return preset.gameplay_region
    o = preset.output
    lower_aspect = o.width / (o.height * (1 - preset.facecam_height))
    w = min(1.0, (src.height * lower_aspect) / src.width)
    return Region(x=round((1 - w) / 2, 4), y=0.0, w=round(w, 4), h=1.0)


def build_edl(
    clip: RefinedClip,
    words: list[Word],
    source: SourceInfo,
    preset: PresetConfig,
    *,
    emphasis: set[int] | None = None,
    face_track: list[tuple[float, float, float]] | None = None,
    scene_cuts: list[float] | None = None,
) -> EDL:
    """face_track: [(source_time, cx, cy)] normalised; scene_cuts: source-time scene boundaries."""
    notes = list(clip.notes)
    start, end = clip.start, clip.end

    # Vlog/tutorial: prefer starting and ending on a scene boundary (context-preserving cuts).
    if preset.preset_type == "vlog" and scene_cuts:
        start, end, n = snap_to_scene_cuts(start, end, words, scene_cuts)
        notes += n

    in_clip = words_in_range(words, start, end)
    cw = [w for _, w in in_clip]
    plan = plan_pacing(cw, start, end, **preset.pacing.model_dump())
    tmap = TimelineMap(plan.segments)

    segments = [Segment(src_in=a, src_out=b, out_in=o, out_out=round(o + (b - a), 3))
                for (a, b), o in zip(plan.segments, tmap.starts)]
    removed = [RemovedSilence(src_start=r.src_start, src_end=r.src_end, kept=r.kept) for r in plan.removed]

    emphasis = emphasis or set()
    captions = [
        CaptionWord(text=w.text, out_start=tmap.src_to_out(w.start),
                    out_end=max(tmap.src_to_out(w.end), tmap.src_to_out(w.start) + 0.01),
                    emphasis=i in emphasis)
        for i, w in in_clip
    ]

    total = tmap.total
    layout = Layout(safe_zone=Layout().safe_zone)
    camera = Camera(mode="static_center", keyframes=[CameraKeyframe(t=0, cx=0.5, cy=0.5, zoom=1.0)])

    if preset.preset_type == "gaming":
        if preset.facecam_region is None:
            raise ValueError("gaming preset requires facecam_region")
        layout = Layout(type="split_vertical", facecam_region=preset.facecam_region,
                        gameplay_region=_gameplay_region(source, preset), facecam_height=preset.facecam_height)
        camera = Camera(mode="static_center", keyframes=[])
    elif preset.preset_type == "talking_head":
        if face_track:
            sm = smooth_track(sorted(face_track))
            sm = [(tmap.src_to_out(t), x, y) for t, x, y in sm if tmap.contains(t)]
            uniq: list[tuple[float, float, float]] = []
            for p in sm:  # drop duplicate output times caused by removed gaps
                if not uniq or p[0] > uniq[-1][0]:
                    uniq.append(p)
            if uniq:
                track = decimate(uniq, 0.5)
                zooms = (plan_zoom_events([tmap.src_to_out(words[i].start) for i in emphasis if tmap.contains(words[i].start)], total)
                         if preset.zoom_enabled else [(0.0, 1.0), (total, 1.0)])
                if not zooms:
                    zooms = [(0.0, 1.0), (total, 1.0)]
                times = sorted({0.0, total, *[p[0] for p in track], *[z[0] for z in zooms]})
                kfs = []
                for t in times:
                    cx, cy = lerp_series(track, t)
                    z = lerp_series(zooms, t)[0] if len(zooms) > 1 else 1.0
                    cx, cy = clamp_center(cx, cy, z, source.width, source.height)
                    kfs.append(CameraKeyframe(t=round(t, 3), cx=round(cx, 4), cy=round(cy, 4), zoom=round(z, 4)))
                camera = Camera(mode="face_track", keyframes=kfs)
        if camera.mode != "face_track":
            notes.append("no face track available: static center crop, zoom effects disabled")
    else:  # vlog
        notes.append("center crop (smart crop not implemented for vlog preset)")

    cuts_out = sorted({tmap.src_to_out(c) for c in (scene_cuts or []) if tmap.contains(c) and 0 < tmap.src_to_out(c) < total})

    return EDL(
        preset_type=preset.preset_type,
        clip=ClipMeta(title=clip.selection.title, reason=clip.selection.reason, score=clip.selection.score,
                      source=clip.selection.source, first_sentence=clip.first_sentence,
                      last_sentence=clip.last_sentence, notes=notes),
        source=source, segments=segments, removed_silences=removed, captions=captions,
        caption_style=preset.captions, camera=camera, layout=layout, scene_cuts=cuts_out,
        audio=preset.audio, watermark=preset.watermark, output=preset.output,
    )
