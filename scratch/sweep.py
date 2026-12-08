"""Per-workload worst-case recall across thresholds.

Run: python3 -I scratch/sweep.py
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import dedupsig as mod
from sim import make_workload, recall


def _as_text(words):
    return " ".join("w%02d" % w for w in words)


def main():
    results = {}
    for seed in range(5000, 6500):
        dist = seed % 4
        raw_samples, raw_queries, truth = make_workload(seed, dist)
        samples = [{"text": _as_text(w), "label": label} for w, label in raw_samples]
        queries = [{"text": _as_text(w)} for w in raw_queries]
        blob = mod.serialize(mod.fit(samples))
        for t in (4, 5, 6, 7):
            model = mod.deserialize(blob)
            model["threshold"] = t
            r = recall(mod.score(model, queries), truth)
            results.setdefault(t, []).append(r)
    for t, vals in results.items():
        below = sum(1 for v in vals if v < 0.85)
        print("T=%d  min=%.4f  p1=%.4f  mean=%.6f  #<0.85=%d"
              % (t, min(vals), sorted(vals)[len(vals) // 100], sum(vals) / len(vals), below))


if __name__ == "__main__":
    main()
