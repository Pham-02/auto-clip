"""Crop geometry, smoothing and zoom planning. Pure math, no video I/O."""
from __future__ import annotations

import math
from typing import Sequence

OUT_ASPECT = 9 / 16


def crop_size_norm(src_w: int, src_h: int, zoom: float = 1.0, aspect: float = OUT_ASPECT) -> tuple[float, float]:
    """Width/height of the 9:16 crop window as fractions of the source frame."""
    h = float(src_h)
    w = h * aspect
    if w > src_w:  # portrait / square source: fit width instead
        w = float(src_w)
        h = w / aspect
    return w / zoom / src_w, h / zoom / src_h


def clamp_center(cx: float, cy: float, zoom: float, src_w: int, src_h: int) -> tuple[float, float]:
    nw, nh = crop_size_norm(src_w, src_h, zoom)
    return (min(max(cx, nw / 2), 1 - nw / 2), min(max(cy, nh / 2), 1 - nh / 2))


def smooth_track(
    samples: Sequence[tuple[float, float, float]], *, alpha: float = 0.3, deadzone: float = 0.02, max_speed: float = 0.12
) -> list[tuple[float, float, float]]:
    """Calm a noisy (t, cx, cy) face track.

    - dead zone: movement smaller than `deadzone` (normalised) is ignored, so the frame holds still
    - exponential smoothing with factor `alpha`
    - speed limit `max_speed` (normalised units / second) so pans never jerk
    """
    out: list[tuple[float, float, float]] = []
    cur: tuple[float, float] | None = None
    prev_t = 0.0
    for t, x, y in samples:
        if cur is None:
            cur = (x, y)
        else:
            dt = max(t - prev_t, 1e-3)
            dx, dy = x - cur[0], y - cur[1]
            if math.hypot(dx, dy) >= deadzone:
                sx, sy = alpha * dx, alpha * dy
                step, cap = math.hypot(sx, sy), max_speed * dt
                if step > cap:
                    sx, sy = sx * cap / step, sy * cap / step
                cur = (cur[0] + sx, cur[1] + sy)
        prev_t = t
        out.append((t, cur[0], cur[1]))
    return out


def decimate(samples: Sequence[tuple], step: float) -> list[tuple]:
    out: list[tuple] = []
    for s in samples:
        if not out or s[0] - out[-1][0] >= step:
            out.append(s)
    if samples and out[-1][0] != samples[-1][0]:
        out.append(samples[-1])
    return out


def lerp_series(points: Sequence[tuple[float, ...]], t: float) -> tuple[float, ...]:
    """Piecewise-linear interpolation of [(t, v1, v2, ...)] sorted by t; clamps outside the range."""
    if t <= points[0][0]:
        return tuple(points[0][1:])
    if t >= points[-1][0]:
        return tuple(points[-1][1:])
    for a, b in zip(points, points[1:]):
        if a[0] <= t <= b[0]:
            f = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
            return tuple(x + f * (y - x) for x, y in zip(a[1:], b[1:]))
    return tuple(points[-1][1:])


def plan_zoom_events(
    event_times: Sequence[float], total: float, *, zoom: float = 1.08, ramp: float = 0.4, hold: float = 2.5, min_spacing: float = 6.0
) -> list[tuple[float, float]]:
    """Subtle punch-ins at emphasis moments: [(t, zoom)] piecewise-linear, base zoom 1.0.

    Events closer than `min_spacing`, or that would run past the clip end, are dropped.
    """
    pts: list[tuple[float, float]] = []
    last = -1e9
    for te in sorted(event_times):
        if te - last < min_spacing or te + hold + ramp > total or te < 0.5:
            continue
        pts += [(te, 1.0), (te + ramp, zoom), (te + hold, zoom), (te + hold + ramp, 1.0)]
        last = te
    return pts
