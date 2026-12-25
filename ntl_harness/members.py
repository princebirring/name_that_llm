"""Example members. `char_nb` needs only the competition data and numpy; it is the CPU placeholder
that proves the template end to end. Real members (the fork's readers, PRI-12 pool models) plug in
the same way: declare a `Member` with required files, return probabilities in label order."""
import re
import zlib
from collections import Counter

import numpy as np

from .inputs import Member
from .runner import Spec

HASH_DIM = 2**18
MAX_TRAIN = 20000  # keeps the placeholder fast; real members do their own loading


def _grams(text, n=(3, 4)):
    text = re.sub(r"\s+", " ", text.lower())
    for k in n:
        for i in range(len(text) - k + 1):
            yield zlib.crc32(text[i:i + k].encode()) % HASH_DIM


def _bag(text):
    return Counter(_grams(text))


def char_nb_fit(ctx):
    """Multinomial naive Bayes over hashed char 3/4-grams. Uses a subset to stay fast."""
    index = {lab: i for i, lab in enumerate(ctx.labels)}
    train = ctx.train.sample(n=min(len(ctx.train), MAX_TRAIN), random_state=0)
    counts = np.ones((len(ctx.labels), HASH_DIM), dtype=np.float32)  # Laplace
    for text, lab in zip(train["text"], train["model"]):
        for g, c in _bag(text).items():
            counts[index[lab], g] += c
    return np.log(counts / counts.sum(axis=1, keepdims=True))


def char_nb_predict(ctx):
    logp = ctx.state
    out = np.zeros((len(ctx.test), len(ctx.labels)))
    for i, text in enumerate(ctx.test["text"]):
        bag = _bag(text)
        idx = np.fromiter(bag.keys(), dtype=np.int64)
        cnt = np.fromiter(bag.values(), dtype=np.float64)
        s = logp[:, idx] @ cnt
        s -= s.max()
        p = np.exp(s)
        out[i] = p / p.sum()
    return out


def char_nb():
    return Spec(Member("char_nb", [], {}), char_nb_predict, 1.0, char_nb_fit)
