from autoclip_worker.engine.candidates import generate_candidates, hook_score, select_local
from autoclip_worker.engine.transcript import build_sentences, clean_words


def test_candidates_are_sentence_aligned_and_in_range(words, sentences):
    cands = generate_candidates(sentences, words, min_dur=30, max_dur=60)
    assert cands
    for c in cands:
        assert 30 <= c.duration <= 60
        assert c.start == sentences[c.first_sentence].start and c.end == sentences[c.last_sentence].end
        assert 0 <= c.score <= 100


def test_local_selection_non_overlapping_and_sorted(words, sentences):
    cands = generate_candidates(sentences, words)
    sel = select_local(cands, sentences, 4)
    assert len(sel) == 4
    spans = [(sentences[s.first_sentence].start, sentences[s.last_sentence].end) for s in sel]
    assert spans == sorted(spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert all(s.source == "local" and s.reason for s in sel)


def test_filler_intro_is_penalised_vs_hook(words, sentences):
    cands = generate_candidates(sentences, words, min_dur=30, max_dur=60)
    filler = [c for c in cands if c.first_sentence == 0]
    assert filler and all(c.components["filler_intro"] == 1.0 for c in filler)
    best = max(cands, key=lambda c: c.score)
    assert best.components["filler_intro"] == 0.0


def test_hook_score_prefers_question_over_flat_statement(sentences):
    q = build_sentences(clean_words([{"text": t, "start": i * .3, "end": i * .3 + .25} for i, t in
                                     enumerate("Why do most people fail at this?".split())]))[0]
    flat = build_sentences(clean_words([{"text": t, "start": i * .3, "end": i * .3 + .25} for i, t in
                                        enumerate("and then we went over there.".split())]))[0]
    assert hook_score(q) > hook_score(flat)


def test_short_source_relaxes_minimum(words):
    short = [w for w in words if w.end < 40]
    s = build_sentences(short)
    assert generate_candidates(s, short, min_dur=30, max_dur=60)
