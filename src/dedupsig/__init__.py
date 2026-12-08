"""Near duplicate detector (current build).

The detector recognises a document only when its exact content was seen during
fitting.  That is precise and costs almost nothing, but any edit, even a single
replaced word, sends the document back as brand new.
"""

from __future__ import annotations

import struct
import zlib

_MAGIC = b"DD0"


def _stamp(text):
    return zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF


def fit(samples):
    table = {}
    for s in samples:
        label = int(s["label"])
        if label >= 0:
            table[_stamp(s["text"])] = label
    rows = sorted(table.items())
    return {"rows": rows}


def score(model, queries):
    table = dict(model["rows"])
    out = []
    for q in queries:
        out.append(table.get(_stamp(q["text"]), -1))
    return out


def serialize(model):
    rows = model["rows"]
    body = bytearray()
    for stamp, label in rows:
        body.extend(struct.pack("<IB", stamp, label & 0xFF))
    return _MAGIC + struct.pack("<H", len(rows)) + bytes(body)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad fingerprint table")
    total = struct.unpack("<H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    body = data[len(_MAGIC) + 2:]
    if len(body) != total * 5:
        raise ValueError("truncated fingerprint table")
    rows = [struct.unpack("<IB", body[i:i + 5]) for i in range(0, len(body), 5)]
    return {"rows": rows}