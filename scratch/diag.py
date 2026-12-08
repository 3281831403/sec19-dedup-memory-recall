"""Diagnose score distributions: true queries vs novel queries.

Run: python3 -I scratch/diag.py
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import dedupsig as mod
from sim import make_workload


def _as_text(words):
    return " ".join("w%02d" % w for w in words)


def main():
    # Histogram of best-match scores over many workloads.
    true_hist = {}
    novel_hist = {}
    fp_examples = []
    for seed in range(5000, 6500):
        dist = seed % 4
        raw_samples, raw_queries, truth = make_workload(seed, dist)
        samples = [{"text": _as_text(w), "label": label} for w, label in raw_samples]
        queries = [{"text": _as_text(w)} for w in raw_queries]
        model = mod.deserialize(mod.serialize(mod.fit(samples)))

        # Recompute per-query best score directly from restored profiles
        wid = {w: i for i, w in enumerate(model["vocab"])}
        for q, want in zip(queries, truth):
            toks = q["text"].split()
            best = -1
            best_label = -1
            for label, prof in model["profiles"]:
                s = sum(
                    1
                    for pos, pid in enumerate(prof)
                    if pid != 0xFF and pos < len(toks) and wid.get(toks[pos]) == pid
                )
                if s > best:
                    best, best_label = s, label
            bucket = true_hist if want != -1 else novel_hist
            bucket[best] = bucket.get(best, 0) + 1
            if want == -1 and best >= 5 and len(fp_examples) < 5:
                fp_examples.append((seed, dist, best, best_label, q["text"]))

    print("true-query best-score histogram:", dict(sorted(true_hist.items())))
    print("novel-query best-score histogram:", dict(sorted(novel_hist.items())))
    print("novel FPs (score>=5):", sum(v for k, v in novel_hist.items() if k >= 5))
    print("true misses (score<5):", sum(v for k, v in true_hist.items() if k < 5))
    for ex in fp_examples:
        print("  FP example:", ex)


if __name__ == "__main__":
    main()
