"""Monte Carlo harness mirroring tests/test_public.py workload generation.

Tests candidate fingerprint strategies over many seeds. Standard library only.
Run: python -I scratch/sim.py
"""

from __future__ import annotations

import random

CLUSTERS = 40
VOCAB = 24
DOC_WORDS = 10
BACKGROUND = 60
MUTATIONS = [0.07, 0.05, 0.09, 0.06]


def _word(rng):
    return rng.randrange(VOCAB)


def _doc(rng):
    return [_word(rng) for _ in range(DOC_WORDS)]


def _mutate(rng, words, rate):
    out = list(words)
    for i in range(len(out)):
        if rng.random() < rate:
            out[i] = _word(rng)
    return out


def make_workload(seed, dist=0, mutation=None):
    rng = random.Random(seed)
    if mutation is None:
        mutation = MUTATIONS[dist]
    bases = {label: _doc(rng) for label in range(CLUSTERS)}
    samples = []
    for label in range(CLUSTERS):
        samples.append((list(bases[label]), label))
        for _ in range(3):
            samples.append((_mutate(rng, bases[label], mutation), label))
    for _ in range(BACKGROUND):
        samples.append((_doc(rng), -1))
    rng.shuffle(samples)
    queries = []
    truth = []
    for label in range(CLUSTERS):
        for _ in range(2):
            queries.append(_mutate(rng, bases[label], mutation))
            truth.append(label)
    for _ in range(BACKGROUND):
        queries.append(_doc(rng))
        truth.append(-1)
    return samples, queries, truth


# ---------------- strategies ----------------

def fit_majority(samples):
    """One profile per cluster: per-position majority word, tie -> smallest."""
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
            best = max(range(VOCAB), key=lambda w: (counts[w], -w))
            prof.append(best)
        profiles[label] = prof
    return profiles


def score_majority(profiles, queries, threshold):
    labels = sorted(profiles)
    preds = []
    for q in queries:
        best_label, best_score = -1, -1
        for label in labels:
            p = profiles[label]
            s = sum(1 for a, b in zip(q, p) if a == b)
            if s > best_score:
                best_score, best_label = s, label
        preds.append(best_label if best_score >= threshold else -1)
    return preds


def recall(preds, truth):
    return sum(1 for p, t in zip(preds, truth) if p == t) / len(truth)


def main():
    # Bench-style seeds (large): seeds 7000, 7013, 7026, 7039 with dists 0..3
    bench_cases = [(7000 + 13 * i, i) for i in range(4)]
    # Public test seeds
    test_cases = [(95, 0), (96, 1), (97, 2), (98, 3), (99, 0)]
    hidden_cases = [(1101, 0), (1102, 1), (1103, 2), (1104, 3), (1105, 1)]
    # Stress: many random seeds across all dists
    stress = [(seed, dist) for seed in range(2000, 2080) for dist in range(4)]
    # Wide stress + harsher mutation rates than the spec
    wide = [(seed, dist) for seed in range(3000, 3300) for dist in range(4)]
    harsh = [(seed, dist, m) for seed in range(4000, 4060) for dist, m in
             ((0, 0.12), (1, 0.15), (2, 0.20), (3, 0.25))]

    for name, cases in [
        ("bench", bench_cases),
        ("tests", test_cases),
        ("hidden", hidden_cases),
        ("stress", stress),
        ("wide", wide),
    ]:
        print("== %s (%d cases) ==" % (name, len(cases)))
        for t in (3, 4, 5, 6):
            vals = []
            worst = (1.1, None)
            for seed, dist in cases:
                samples, queries, truth = make_workload(seed, dist)
                profiles = fit_majority(samples)
                preds = score_majority(profiles, queries, t)
                r = recall(preds, truth)
                vals.append(r)
                if r < worst[0]:
                    worst = (r, (seed, dist))
            print(
                "  T=%d  min=%.4f %s  mean=%.4f  #<0.85=%d"
                % (t, min(vals), worst[1], sum(vals) / len(vals), sum(1 for v in vals if v < 0.85))
            )

    print("== harsh (mutation above spec, 240 cases) ==")
    for t in (4, 5, 6):
        vals = []
        worst = (1.1, None)
        for seed, dist, m in harsh:
            samples, queries, truth = make_workload(seed, dist, mutation=m)
            profiles = fit_majority(samples)
            preds = score_majority(profiles, queries, t)
            r = recall(preds, truth)
            vals.append(r)
            if r < worst[0]:
                worst = (r, (seed, dist, m))
        print("  T=%d  min=%.4f %s  mean=%.4f  #<0.85=%d"
              % (t, min(vals), worst[1], sum(vals) / len(vals), sum(1 for v in vals if v < 0.85)))

    # Small-scale benchmark: mutation forced to 0.0
    print("== small (mutation=0.0) ==")
    for t in (3, 4, 5, 6):
        vals = []
        for seed, dist in [(7000, 0), (7013, 1)]:
            samples, queries, truth = make_workload(seed, dist, mutation=0.0)
            profiles = fit_majority(samples)
            preds = score_majority(profiles, queries, t)
            vals.append(recall(preds, truth))
        print("  T=%d  recalls=%s" % (t, ["%.4f" % v for v in vals]))

    # Error breakdown for bench cases at T=5
    print("== breakdown bench T=5 ==")
    for seed, dist in bench_cases:
        samples, queries, truth = make_workload(seed, dist)
        profiles = fit_majority(samples)
        preds = score_majority(profiles, queries, 5)
        fp_novel = sum(1 for p, t in zip(preds, truth) if t == -1 and p != -1)
        miss_real = sum(1 for p, t in zip(preds, truth) if t != -1 and p != t)
        wrong_label = sum(1 for p, t in zip(preds, truth) if t != -1 and p != -1 and p != t)
        print("  seed=%d dist=%d recall=%.4f novel_FP=%d real_miss=%d wrong_label=%d"
              % (seed, dist, recall(preds, truth), fp_novel, miss_real, wrong_label))


if __name__ == "__main__":
    main()
