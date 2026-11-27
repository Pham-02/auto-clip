# Editorial Intelligence Engine (Phase 0)

Pure Python library at `worker/autoclip_worker/engine/`. No Supabase, R2, FFmpeg or network
dependency: transcript + optional signals in, validated EDLs out.

## Pipeline

| Stage | Module | Notes |
|---|---|---|
| Normalise ASR words | `transcript.clean_words` | strips text, sorts, fixes overlaps |
| Sentences, pauses, topics | `transcript` | abbreviation-aware; topic segmentation is lexical cohesion with a relative threshold |
| Candidates + local scorer | `candidates` | sentence-aligned windows only; hook, closure, duration fit, density, energy, topic coherence; filler-intro and dangling-opener penalties; per-preset weights |
| LLM protocol | `gemini_protocol` | model picks **sentence indices**; `parse_response` validates range, duration, overlap; invalid clips are dropped with a recorded reason |
| Boundary refinement | `refine` | trims filler openers, finishes incomplete thoughts, pads without entering a neighbouring word; vlog scene-cut snapping only inside silence |
| Pacing | `pacing` | pauses >= 0.7 s compressed to ~0.3 s; cuts leave >= 100 ms around every word |
| Camera | `camera` | 9:16 crop geometry, dead-zone/speed-limited smoothing, subtle zoom events with minimum spacing |
| EDL | `edl`, `builder` | preset-specific strategy; output timeline derived only through the segment mapping |
| Validation | `validator` | runs before any render; errors block it |
| Orchestration | `pipeline.run_engine` | Gemini response optional; local fallback and top-up are recorded in `issues` |

## Running it

```bash
cd worker
pip install -r requirements.txt
python -m pytest                       # 42 tests
python -m autoclip_worker.engine --transcript t.json --preset talking_head --clips 3 --out-dir out/
python -m autoclip_worker.engine --transcript t.json --print-prompt   # prompt to send to Gemini
```

`t.json`: `{"duration": 612.4, "width": 1920, "height": 1080, "words": [{"text","start","end"}],
"energy_rms_per_second": [...], "scene_cuts": [...]}` (the last two optional).

## What is real and what is not yet

- Real: selection, boundary refinement, pause compression, caption timing, EDL build + validation,
  Gemini response validation, local fallback.
- Inputs the engine expects from later phases: transcript (faster-whisper, Phase 2), RMS energy and
  scene cuts (FFmpeg/PySceneDetect, Phase 2/3), face track (MediaPipe, Phase 3).
- Without a face track, talking_head falls back to a static center crop with zoom disabled, and says so
  in `clip.notes`. Vlog is center crop plus scene-boundary snapping, not smart reframing.
- Gaming "reaction-based" highlights come from audio energy and transcript signals, not game-event vision.
- Pause cuts currently trust Whisper word times plus a 100 ms margin. Phase 3 will additionally snap each
  cut to the quietest audio inside the gap.
- Noise reduction, loudness normalisation, music ducking and post-render QA are described in the EDL's
  `audio` block but executed in Phase 3.

## Contracts

`docs/edl.schema.json` and `docs/preset.schema.json` are generated from the pydantic models and are the
source for the frontend's TypeScript types.
