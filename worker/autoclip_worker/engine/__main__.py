"""CLI: python -m autoclip_worker.engine --transcript t.json --preset talking_head --out-dir out/

transcript.json: {"duration": 612.4, "width": 1920, "height": 1080, "words": [{"text","start","end"}...],
                  "energy_rms_per_second": [...] (optional), "scene_cuts": [...] (optional)}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .edl import EDL, SourceInfo
from .gemini_protocol import build_prompt
from .pipeline import run_engine
from .presets import default_preset
from .signals import energy_zscores
from .transcript import build_sentences, clean_words


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="autoclip-engine")
    p.add_argument("--transcript", required=True)
    p.add_argument("--preset", default="talking_head", choices=["talking_head", "gaming", "vlog"])
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--llm-response", help="saved Gemini JSON response; omit to use the local fallback selector")
    p.add_argument("--print-prompt", action="store_true", help="print the Gemini prompt and exit")
    p.add_argument("--out-dir", default="out")
    a = p.parse_args(argv)

    data = json.loads(Path(a.transcript).read_text())
    preset = default_preset(a.preset)
    preset.target_clip_count = a.clips
    source = SourceInfo(duration=data["duration"], width=data.get("width", 1920), height=data.get("height", 1080),
                        fps=data.get("fps", 30.0))
    if a.print_prompt:
        words = clean_words(data["words"])
        print(build_prompt(build_sentences(words), a.clips, preset.min_duration, preset.max_duration, a.preset))
        return 0
    energy = energy_zscores(data["energy_rms_per_second"]) if data.get("energy_rms_per_second") else None
    raw = Path(a.llm_response).read_text() if a.llm_response else None
    res = run_engine(data["words"], source, preset, llm_response=raw, energy=energy, scene_cuts=data.get("scene_cuts"))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for i, c in enumerate(res.clips, 1):
        (out / f"clip_{i:03d}.edl.json").write_text(c.edl.model_dump_json(indent=2))
        status = "OK" if c.report.ok else "INVALID"
        print(f"clip_{i:03d} [{status}] {c.edl.output_duration:5.1f}s  {c.edl.clip.title}")
        for e in c.report.errors:
            print("   error:", e)
            rc = 1
        for w in c.report.warnings:
            print("   warn: ", w)
    for issue in res.issues:
        print("note:", issue)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
