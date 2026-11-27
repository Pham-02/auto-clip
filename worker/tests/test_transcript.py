from autoclip_worker.engine.transcript import build_sentences, clean_words, ends_sentence, find_pauses, topic_boundaries


def test_sentence_split_and_abbreviations():
    ws = clean_words([
        {"text": " Hello", "start": 0, "end": .4}, {"text": "world.", "start": .5, "end": 1},
        {"text": "Mr.", "start": 1.1, "end": 1.3}, {"text": "Smith", "start": 1.3, "end": 1.6},
        {"text": "left!", "start": 1.7, "end": 2},
    ])
    assert [s.text for s in build_sentences(ws)] == ["Hello world.", "Mr. Smith left!"]
    assert not ends_sentence("U.S.") and ends_sentence('done."')


def test_long_gap_splits_sentence():
    ws = clean_words([{"text": "no", "start": 0, "end": .3}, {"text": "punct", "start": .4, "end": .7},
                      {"text": "here", "start": 2.5, "end": 2.8}])
    assert len(build_sentences(ws)) == 2


def test_overlapping_asr_words_are_fixed():
    ws = clean_words([{"text": "a", "start": 0, "end": 1.0}, {"text": "b", "start": 0.8, "end": 1.2}])
    assert ws[0].end <= ws[1].start


def test_sentences_cover_all_words_contiguously(words, sentences):
    assert sentences[0].first_word == 0 and sentences[-1].last_word == len(words) - 1
    for a, b in zip(sentences, sentences[1:]):
        assert b.first_word == a.last_word + 1 and [s.index for s in sentences] == list(range(len(sentences)))


def test_pauses_and_topics(words, sentences):
    assert all(e - s >= 0.3 for _, s, e in find_pauses(words))
    bounds = topic_boundaries(sentences)
    assert len(bounds) >= 2 and bounds == sorted(bounds)
