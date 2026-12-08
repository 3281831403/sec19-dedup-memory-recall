"""Public acceptance tests for the near duplicate detector.

The signature table is serialised and restored before any document is matched,
so only the shipped bytes can decide a cluster.
"""

from __future__ import annotations

import random

import pytest

import dedupsig as mod

QUALITY_MIN = 0.85
SIZE_MAX = 704
CASES = [(95, 0), (96, 1), (97, 2), (98, 3), (99, 0)]
HIDDEN_CASES = [(1101, 0), (1102, 1), (1103, 2), (1104, 3), (1105, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"mutation": 0.0}},
    "large": {"dists": [0, 1, 2, 3], "params": {}},
}

CLUSTERS = 40
VOCAB = 24
DOC_WORDS = 10
BACKGROUND = 60


def _word(rng):
    return "w%02d" % rng.randrange(VOCAB)


def _doc(rng):
    return " ".join(_word(rng) for _ in range(DOC_WORDS))


def _mutate(rng, text, rate):
    words = text.split()
    for index in range(len(words)):
        if rng.random() < rate:
            words[index] = _word(rng)
    return " ".join(words)


def make_workload(seed, dist=0, mutation=None, n_query=None):
    rng = random.Random(seed)
    if mutation is None:
        mutation = [0.07, 0.05, 0.09, 0.06][dist]
    if n_query is None:
        n_query = CLUSTERS
    bases = {label: _doc(rng) for label in range(CLUSTERS)}
    samples = []
    for label in range(CLUSTERS):
        samples.append({"text": bases[label], "label": label})
        for _ in range(3):
            samples.append({"text": _mutate(rng, bases[label], mutation), "label": label})
    for _ in range(BACKGROUND):
        samples.append({"text": _doc(rng), "label": -1})
    rng.shuffle(samples)

    queries = []
    truth = []
    for label in range(CLUSTERS):
        for _ in range(2):
            queries.append({"text": _mutate(rng, bases[label], mutation)})
            truth.append(label)
    for _ in range(BACKGROUND):
        queries.append({"text": _doc(rng)})
        truth.append(-1)
    return {"samples": samples, "queries": queries, "truth": truth}


def recall(preds, truth):
    hits = 0
    for pred, want in zip(preds, truth):
        if pred == want:
            hits += 1
    return hits / len(truth) if truth else 0.0


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert -1 <= value < CLUSTERS


def measure(module, seed, dist=0, mutation=None, n_query=None):
    workload = make_workload(seed, dist, mutation, n_query)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return recall(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, mutation=None, n_query=None):
    quality, size = measure(mod, seed, dist, mutation, n_query)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_light_edits():
    _assert_balanced(95, 0)


def test_heavy_edits():
    _assert_balanced(96, 1)


def test_extreme_edits():
    _assert_balanced(97, 2)


def test_moderate_edits():
    _assert_balanced(98, 3)


def test_table_is_deterministic():
    first = measure(mod, 99, 0)
    second = measure(mod, 99, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX


