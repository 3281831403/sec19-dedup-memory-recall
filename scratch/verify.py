"""Extra validation: hidden seeds, stress seeds, serialization invariants.

Run: python3 -I scratch/verify.py
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import dedupsig as mod
from sim import make_workload, recall

CASES = [(95, 0), (96, 1), (97, 2), (98, 3), (99, 0)]
HIDDEN = [(1101, 0), (1102, 1), (1103, 2), (1104, 3), (1105, 1)]


def _as_text(words):
    return " ".join("w%02d" % w for w in words)


def measure(seed, dist, mutation=None):
    raw_samples, raw_queries, truth = make_workload(seed, dist, mutation)
    workload = {
        "samples": [{"text": _as_text(w), "label": label} for w, label in raw_samples],
        "queries": [{"text": _as_text(w)} for w in raw_queries],
        "truth": truth,
    }
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    return recall(preds, workload["truth"]), len(data), data, preds, workload["truth"]


def main():
    worst = 1.1
    sizes = set()
    for name, cases in [("public", CASES), ("hidden", HIDDEN)]:
        print("== %s ==" % name)
        for seed, dist in cases:
            r, size, _, _, _ = measure(seed, dist)
            sizes.add(size)
            worst = min(worst, r)
            print("  seed=%4d dist=%d recall=%.4f size=%d %s"
                  % (seed, dist, r, size, "ok" if r >= 0.85 and size <= 704 else "FAIL"))

    print("== stress 1500 workloads ==")
    fails = 0
    for seed in range(5000, 6500):
        dist = seed % 4
        r, size, _, _, _ = measure(seed, dist)
        sizes.add(size)
        if r < 0.85 or size > 704:
            fails += 1
            print("  FAIL seed=%d dist=%d recall=%.4f size=%d" % (seed, dist, r, size))
    print("  failures=%d, distinct sizes=%s, worst=%.4f" % (fails, sorted(sizes), worst))

    print("== determinism across serialize round trips ==")
    raw_samples, raw_queries, _ = make_workload(99, 0)
    samples = [{"text": _as_text(w), "label": label} for w, label in raw_samples]
    queries = [{"text": _as_text(w)} for w in raw_queries]
    d1 = mod.serialize(mod.fit(samples))
    d2 = mod.serialize(mod.fit(samples))
    assert d1 == d2, "serialized bytes must be deterministic"
    p1 = mod.score(mod.deserialize(d1), queries)
    p2 = mod.score(mod.deserialize(bytearray(d1)), queries)
    assert p1 == p2 and all(isinstance(x, int) and not isinstance(x, bool) for x in p1)
    print("  identical bytes on refit; bytearray input accepted; preds plain ints")

    print("== malformed tables rejected ==")
    bad_inputs = [
        b"", b"XX1" + d1[3:], d1[:-1], d1 + b"\x00", b"DD1",
        b"DD1\xff", b"not a table",
    ]
    for bad in bad_inputs:
        try:
            mod.deserialize(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted malformed table: %r" % bad[:8])
    print("  %d malformed inputs all rejected" % len(bad_inputs))

    print("== edge inputs ==")
    # empty fit: table with no profiles -> everything is -1
    m0 = mod.fit([])
    d0 = mod.serialize(m0)
    assert mod.score(mod.deserialize(d0), [{"text": "w01 w02"}]) == [-1]
    # background-only fit likewise
    m1 = mod.fit([{"text": "w00 w00", "label": -1}])
    assert mod.score(mod.deserialize(mod.serialize(m1)), [{"text": "w00 w00"}]) == [-1]
    # short / empty query never raises and returns -1 when below threshold
    raw_samples, _, _ = make_workload(95, 0)
    samples = [{"text": _as_text(w), "label": label} for w, label in raw_samples]
    model = mod.deserialize(mod.serialize(mod.fit(samples)))
    out = mod.score(model, [{"text": ""}, {"text": "w01"}, {"text": " ".join(["w00"] * 10)}])
    assert all(isinstance(x, int) for x in out)
    assert out[0] == -1 and out[1] == -1
    print("  empty fit, -1-only fit, empty/short queries handled:", out)

    print("ALL EXTRA CHECKS PASSED")


if __name__ == "__main__":
    main()
