import random

import pytest

from autoclip_worker.engine.edl import SourceInfo
from autoclip_worker.engine.transcript import build_sentences, clean_words

TOPICS = [
    "camera lens aperture shutter exposure sensor focus tripod lighting portrait".split(),
    "garden tomato soil compost seeds watering harvest greenhouse pruning roots".split(),
    "budget savings invoice mortgage interest salary pension credit deposit taxes".split(),
    "python function module testing compiler variable database server deploy cache".split(),
    "marathon sprint stretching hydration cadence recovery endurance training pacing cleats".split(),
]
GLUE = "the and with when you can really need about what that will make just".split()


def make_transcript(seed: int = 7, target: float = 600.0):
    """~10 minutes of synthetic speech: topic blocks, a filler intro, hook sentences, mid-sentence pauses."""
    rng = random.Random(seed)
    words, t = [], 0.0

    def say(tokens, mid_pause=False):
        nonlocal t
        for k, tok in enumerate(tokens):
            d = rng.uniform(0.22, 0.42)
            words.append({"text": tok, "start": round(t, 3), "end": round(t + d, 3)})
            t += d + rng.uniform(0.02, 0.10)
            if mid_pause and k == len(tokens) // 2:
                t += rng.uniform(0.8, 1.2)  # dead air inside a sentence (<1.0 keeps one sentence mostly)

    say("So um hi everyone welcome back.".split())
    t += 0.5
    block = 0
    n = 0
    while t < target:
        vocab = TOPICS[(block // 22) % len(TOPICS)]
        n_words = rng.randint(8, 16)
        toks = [rng.choice(vocab) if rng.random() < 0.5 else rng.choice(GLUE) for _ in range(n_words)]
        if block % 22 == 0:
            toks = ["Why", "do", "most", "people", "get", rng.choice(vocab), "completely", "wrong", "every", "time"] + toks[:4]
            toks[-1] += "?"
        else:
            toks[0] = toks[0].capitalize()
            toks[-1] += "." if rng.random() < 0.9 else "!"
        say(toks, mid_pause=rng.random() < 0.12)
        t += rng.choice([0.25, 0.4, 0.6, 0.9, 1.3])
        block += 1
        n += 1
    return words, round(t + 1.0, 3)


@pytest.fixture(scope="session")
def transcript():
    words, duration = make_transcript()
    return words, duration


@pytest.fixture(scope="session")
def source(transcript):
    return SourceInfo(duration=transcript[1], width=1920, height=1080, fps=30)


@pytest.fixture(scope="session")
def words(transcript):
    return clean_words(transcript[0])


@pytest.fixture(scope="session")
def sentences(words):
    return build_sentences(words)
