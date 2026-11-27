import json

import pytest

from autoclip_worker.engine.__main__ import main
from autoclip_worker.engine.edl import EDL
from autoclip_worker.engine.pipeline import run_engine
from autoclip_worker.engine.presets import default_preset


def test_fallback_when_gemini_unavailable(transcript, source):
    res = run_engine(transcript[0], source, default_preset("talking_head"), llm_response=None)
    assert len(res.clips) == 3 and res.selection_source == "local"
    assert all(c.report.ok for c in res.clips), [c.report.errors for c in res.clips]


def test_fallback_when_gemini_returns_garbage(transcript, source):
    res = run_engine(transcript[0], source, default_preset("talking_head"), llm_response="nope")
    assert len(res.clips) == 3 and res.selection_source == "local"
    assert any("unparseable" in i for i in res.issues)


def test_gemini_selection_used_and_topped_up_with_local(transcript, source, sentences):
    i, j = next((i, j) for i in range(20, len(sentences)) for j in range(i, len(sentences))
                if 38 <= sentences[j].end - sentences[i].start <= 50)
    raw = json.dumps({"clips": [{"start_sentence": i, "end_sentence": j, "title": "Gemini pick", "reason": "great", "score": 95}]})
    res = run_engine(transcript[0], source, default_preset("talking_head"), llm_response=raw)
    assert len(res.clips) == 3 and res.selection_source == "gemini"
    assert any(c.edl.clip.source == "gemini" and c.edl.clip.title == "Gemini pick" for c in res.clips)
    assert any("local scorer supplied 2" in x for x in res.issues)
    assert all(c.report.ok for c in res.clips)
    spans = sorted((c.edl.segments[0].src_in, c.edl.segments[-1].src_out) for c in res.clips)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))  # no overlaps


@pytest.mark.parametrize("preset", ["talking_head", "gaming", "vlog"])
def test_every_preset_produces_valid_edls(transcript, source, preset):
    p = default_preset(preset)
    p.target_clip_count = 5
    res = run_engine(transcript[0], source, p)
    assert len(res.clips) == 5 and all(c.report.ok for c in res.clips)
    assert all(25 <= c.edl.output_duration <= 70 for c in res.clips)


def test_cli_end_to_end(tmp_path, transcript):
    words, dur = transcript
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"duration": dur, "words": words}))
    assert main(["--transcript", str(t), "--out-dir", str(tmp_path / "out"), "--clips", "3"]) == 0
    files = sorted((tmp_path / "out").glob("*.edl.json"))
    assert len(files) == 3
    EDL.model_validate_json(files[0].read_text())
