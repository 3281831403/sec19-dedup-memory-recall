"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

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


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
