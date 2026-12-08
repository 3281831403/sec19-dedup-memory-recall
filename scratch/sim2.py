"""Compare single-word profile vs top-2-per-position profile.

Run: python3 -I scratch/sim2.py
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import (
    CLUSTERS,
    VOCAB,
    DOC_WORDS,
    make_workload,
    fit_majority,
    score_majority,
    recall,
)


def fit_top2(samples):
    groups = {}
    for words, label in samples:
        if label >= 0:
            groups.setdefault(label, []).append(words)
    profiles = {}
    for label, docs in groups.items():
        prof = []
        for pos in range(DOC_WORDS):
            counts = [0] * VOCAB
            for d in docs:
                counts[d[pos]] += 1
            order = sorted(range(VOCAB), key=lambda w: (-counts[w], w))
            prof.append((order[0], order[1]))
        profiles[label] = prof
    return profiles


def score_top2(profiles, queries, threshold):
    labels = sorted(profiles)
    preds = []
    for q in queries:
        best_label, best_score = -1, -1
        for label in labels:
            s = sum(1 for a, pair in zip(q, profiles[label]) if a in pair)
            if s > best_score:
                best_score, best_label = s, label
        preds.append(best_label if best_score >= threshold else -1)
    return preds


def main():
    cases = [(seed, dist) for seed in range(3000, 3300) for dist in range(4)]
    bench = [(7000 + 13 * i, i) for i in range(4)]
    tests = [(95, 0), (96, 1), (97, 2), (98, 3), (99, 0)]
    hidden = [(1101, 0), (1102, 1), (1103, 2), (1104, 3), (1105, 1)]

    for name, cs in [("wide", cases), ("bench", bench), ("tests", tests), ("hidden", hidden)]:
        print("== %s ==" % name)
        for t in (5, 6, 7):
            vals = []
            worst = (1.1, None)
            for seed, dist in cs:
                samples, queries, truth = make_workload(seed, dist)
                profiles = fit_top2(samples)
                preds = score_top2(profiles, queries, t)
                r = recall(preds, truth)
                vals.append(r)
                if r < worst[0]:
                    worst = (r, (seed, dist))
            print("  top2 T=%d min=%.4f %s mean=%.4f #<0.85=%d"
                  % (t, min(vals), worst[1], sum(vals) / len(vals),
                     sum(1 for v in vals if v < 0.85)))
        for t in (5,):
            vals = []
            worst = (1.1, None)
            for seed, dist in cs:
                samples, queries, truth = make_workload(seed, dist)
                profiles = fit_majority(samples)
                preds = score_majority(profiles, queries, t)
                r = recall(preds, truth)
                vals.append(r)
                if r < worst[0]:
                    worst = (r, (seed, dist))
            print("  maj  T=%d min=%.4f %s mean=%.4f #<0.85=%d"
                  % (t, min(vals), worst[1], sum(vals) / len(vals),
                     sum(1 for v in vals if v < 0.85)))

    # novel-FP rates at each threshold for top2 on bench seeds
    print("== top2 novel false positives (bench) ==")
    for seed, dist in bench:
        samples, queries, truth = make_workload(seed, dist)
        profiles = fit_top2(samples)
        for t in (5, 6, 7):
            preds = score_top2(profiles, queries, t)
            fp = sum(1 for p, tr in zip(preds, truth) if tr == -1 and p != -1)
            print("  seed=%d T=%d novel_FP=%d" % (seed, t, fp))


if __name__ == "__main__":
    main()
