import pytest

from autoclip_worker.engine.camera import clamp_center, crop_size_norm, decimate, plan_zoom_events, smooth_track
from autoclip_worker.engine.models import Word
from autoclip_worker.engine.pacing import TimelineMap, plan_pacing, words_in_range


def W(text, s, e):
    return Word(text=text, start=s, end=e)


def test_long_pause_compressed_short_pause_kept():
    ws = [W("a", 0, .3), W("b", .5, .8), W("c", 2.3, 2.6)]  # 0.2s gap kept, 1.5s gap compressed
    p = plan_pacing(ws, 0, 2.6)
    assert len(p.removed) == 1
    r = p.removed[0]
    assert r.src_start == pytest.approx(0.95) and r.src_end == pytest.approx(2.15)
    assert p.segments == [(0, 0.95), (2.15, 2.6)]


def test_cuts_never_touch_any_word_in_realistic_transcript(words):
    """Property test over every 45 s window of the synthetic 10-minute transcript."""
    checked = 0
    for start in range(0, int(words[-1].end) - 45, 7):
        cw = [w for _, w in words_in_range(words, start, start + 45)]
        if len(cw) < 2:
            continue
        p = plan_pacing(cw, cw[0].start, cw[-1].end)
        for r in p.removed:
            assert r.src_end > r.src_start
            for w in cw:  # no overlap, and >= 100 ms margin to every word
                assert w.end <= r.src_start - 0.099 or w.start >= r.src_end + 0.099, (w, r)
            checked += 1
        t = TimelineMap(p.segments)
        assert t.total == pytest.approx(sum(b - a for a, b in p.segments), abs=0.01)
    assert checked > 20


def test_timeline_map_is_monotonic_and_snaps_gaps():
    t = TimelineMap([(0.0, 1.0), (3.0, 4.0)])
    assert t.total == 2.0
    assert t.src_to_out(0.5) == 0.5 and t.src_to_out(3.5) == 1.5
    assert t.src_to_out(2.0) == 1.0  # inside removed gap -> boundary
    outs = [t.src_to_out(x / 10) for x in range(0, 41)]
    assert outs == sorted(outs)


def test_crop_geometry():
    nw, nh = crop_size_norm(1920, 1080, 1.0)
    assert nh == pytest.approx(1.0) and nw == pytest.approx(607.5 / 1920, rel=1e-3)
    cx, cy = clamp_center(0.0, 0.0, 1.0, 1920, 1080)
    assert cx == pytest.approx(nw / 2) and cy == pytest.approx(0.5)
    nw2, nh2 = crop_size_norm(1920, 1080, 1.25)
    assert nh2 == pytest.approx(0.8)


def test_smoothing_deadzone_and_speed_limit():
    jitter = [(i * 0.1, 0.5 + (0.005 if i % 2 else -0.005), 0.5) for i in range(30)]
    sm = smooth_track(jitter)
    assert max(abs(x - 0.5) for _, x, _ in sm) < 0.02  # jitter ignored
    jump = [(0.0, 0.2, 0.5), (0.1, 0.8, 0.5), (0.2, 0.8, 0.5), (1.0, 0.8, 0.5)]
    out = smooth_track(jump)
    for (t0, x0, _), (t1, x1, _) in zip(out, out[1:]):
        assert abs(x1 - x0) <= 0.12 * (t1 - t0) + 1e-9  # never faster than max_speed


def test_decimate_keeps_last_and_zoom_spacing():
    pts = [(i * 0.1, 0.5, 0.5) for i in range(21)]
    d = decimate(pts, 0.5)
    assert d[-1] == pts[-1] and all(b[0] - a[0] >= 0.5 - 1e-9 for a, b in zip(d, d[1:-1]))
    z = plan_zoom_events([3.0, 4.0, 10.0, 59.5], total=60)
    ts = [t for t, v in z if v == 1.08]
    assert 3.0 + 0.4 in ts and 10.4 in ts and 4.4 not in ts and all(t < 58 for t, _ in z)
