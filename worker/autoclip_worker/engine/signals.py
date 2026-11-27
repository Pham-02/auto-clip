"""Audio/visual signal helpers. Inputs are plain arrays so the engine stays I/O-free."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .models import Sentence, Word
from .transcript import gap_after


def energy_zscores(rms_per_second: Sequence[float]) -> dict[int, float]:
    """Per-second loudness as z-scores against the video's own baseline (fair to quiet speakers)."""
    a = np.asarray(rms_per_second, dtype=float)
    if a.size == 0:
        return {}
    std = float(a.std())
    z = (a - a.mean()) / std if std > 1e-9 else np.zeros_like(a)
    return {i: float(v) for i, v in enumerate(z)}


def detect_emphasis(
    words: list[Word], sentences: list[Sentence], energy: dict[int, float] | None = None, z_thresh: float = 1.0
) -> set[int]:
    """Indices of emphasised words: loud sentence-final words, '!' endings and ALL-CAPS words."""
    out: set[int] = set()
    for s in sentences:
        w = words[s.last_word]
        loud = bool(energy) and energy.get(int(w.start), 0.0) >= z_thresh
        if loud or w.text.rstrip("\"')").endswith("!"):
            out.add(s.last_word)
    for i, w in enumerate(words):
        core = re.sub(r"[^A-Za-z]", "", w.text)
        if len(core) >= 3 and core.isupper():
            out.add(i)
        elif energy and energy.get(int(w.start), 0.0) >= z_thresh + 0.5 and gap_after(words, i) >= 0.5:
            out.add(i)
    return out
