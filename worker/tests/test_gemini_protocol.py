import json

from autoclip_worker.engine.gemini_protocol import build_prompt, parse_response


def _find_range(sentences, lo=35, hi=50):
    for i in range(len(sentences)):
        for j in range(i, len(sentences)):
            d = sentences[j].end - sentences[i].start
            if lo <= d <= hi:
                return i, j
    raise AssertionError


def test_valid_response_with_code_fence(sentences):
    i, j = _find_range(sentences)
    raw = "```json\n" + json.dumps({"clips": [{"start_sentence": i, "end_sentence": j, "title": "T", "reason": "R", "score": 88}]}) + "\n```"
    r = parse_response(raw, sentences, 3)
    assert len(r.clips) == 1 and r.clips[0].source == "gemini" and not r.issues


def test_rejects_out_of_range_short_long_overlap_and_garbage(sentences):
    i, j = _find_range(sentences)
    ok = {"start_sentence": i, "end_sentence": j, "title": "ok", "reason": "", "score": 90}
    bad = [
        {"start_sentence": 0, "end_sentence": 10**6, "title": "x", "reason": "", "score": 99},
        {"start_sentence": 5, "end_sentence": 5, "title": "short", "reason": "", "score": 98},
        {"start_sentence": 0, "end_sentence": len(sentences) - 1, "title": "long", "reason": "", "score": 97},
        {"start_sentence": i, "end_sentence": j, "title": "dup", "reason": "", "score": 10},
        {"title": "no indices"},
    ]
    r = parse_response(json.dumps({"clips": bad + [ok]}), sentences, 3)
    assert [c.title for c in r.clips] == ["ok"]
    assert len(r.issues) == 5
    g = parse_response("sorry, I can't do that", sentences, 3)
    assert g.clips == [] and g.issues


def test_score_clamped_and_title_truncated(sentences):
    i, j = _find_range(sentences)
    r = parse_response(json.dumps([{"start_sentence": i, "end_sentence": j, "title": "x" * 200, "reason": "", "score": 1e9}]), sentences, 3)
    assert r.clips[0].score == 100 and len(r.clips[0].title) == 80


def test_prompt_contains_indices_not_raw_timestamp_requests(sentences):
    p = build_prompt(sentences[:5], 3)
    assert "[0]" in p and "sentence indices" in p
