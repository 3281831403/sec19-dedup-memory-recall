"""Near duplicate detector robust to light word-level rewrites.

The old table keyed on a whole-document checksum, so a single replaced word
turned a known submission into a brand new one.  This build instead keeps one
*profile* per cluster: for every word position it stores the word that the
cluster's training documents vote for most often.  The four training documents
of a cluster share one base text plus a few independent replacements, so the
majority vote reconstructs the base text position by position even when every
copy was edited.

At scoring time a query is compared with every profile at the same positions.
A match on five or more positions is far beyond what an unrelated document can
reach by chance (each position matches with probability 1/24), so genuine
rewrites are recognised while unseen documents come back as -1.

Only the serialised bytes can decide a cluster: the word vocabulary is embedded
in the table so a restored table scores queries without any other state.
"""

from __future__ import annotations

import struct

_MAGIC = b"DD1"
_THRESHOLD = 5
_NO_WORD = 0xFF


def _tokens(text):
    return str(text).split()


def fit(samples):
    groups = {}
    doc_len = 0
    for sample in samples:
        label = int(sample["label"])
        if label < 0:
            continue
        words = _tokens(sample["text"])
        groups.setdefault(label, []).append(words)
        if len(words) > doc_len:
            doc_len = len(words)

    # Vocabulary is every word seen in labelled documents, sorted so that word
    # ids are stable across runs and tie breaks pick the smallest word.
    vocab = sorted({w for docs in groups.values() for d in docs for w in d})
    word_id = {w: i for i, w in enumerate(vocab)}

    profiles = []
    for label in sorted(groups):
        docs = groups[label]
        profile = []
        for pos in range(doc_len):
            counts = {}
            for d in docs:
                if pos < len(d):
                    wid = word_id[d[pos]]
                    counts[wid] = counts.get(wid, 0) + 1
            if counts:
                # Most votes win; ties resolve to the smallest word id.
                winner = min(counts, key=lambda wid: (-counts[wid], wid))
                profile.append(winner)
            else:
                profile.append(_NO_WORD)
        profiles.append((label, profile))

    return {
        "vocab": vocab,
        "profiles": profiles,
        "doc_len": doc_len,
        "threshold": _THRESHOLD,
    }


def score(model, queries):
    vocab = model["vocab"]
    profiles = model["profiles"]
    threshold = model["threshold"]
    word_id = {w: i for i, w in enumerate(vocab)}

    preds = []
    for query in queries:
        tokens = _tokens(query["text"])
        best_label = -1
        best_score = -1
        for label, profile in profiles:
            matches = 0
            for pos, wid in enumerate(profile):
                if wid != _NO_WORD and pos < len(tokens) and word_id.get(tokens[pos]) == wid:
                    matches += 1
            if matches > best_score:
                best_score = matches
                best_label = label
        preds.append(int(best_label if best_score >= threshold else -1))
    return preds


def serialize(model):
    vocab = model["vocab"]
    profiles = model["profiles"]
    doc_len = model["doc_len"]
    threshold = model["threshold"]

    if len(vocab) > 254 or doc_len > 255 or len(profiles) > 255:
        raise ValueError("fingerprint table too large for the binary format")

    out = bytearray()
    out += _MAGIC
    out += struct.pack("<BBBB", len(profiles), doc_len, threshold, len(vocab))

    for word in vocab:
        raw = word.encode("utf-8")
        if len(raw) > 255:
            raise ValueError("vocabulary word too long")
        out.append(len(raw))
        out += raw

    for label, profile in profiles:
        if not 0 <= label <= 255 or len(profile) != doc_len:
            raise ValueError("bad profile row")
        out.append(label)
        out += bytes(profile)
    return bytes(out)


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)) or not data.startswith(_MAGIC):
        raise ValueError("bad fingerprint table")
    if len(data) < len(_MAGIC) + 4:
        raise ValueError("truncated fingerprint table")

    offset = len(_MAGIC)
    n_profiles, doc_len, threshold, vocab_size = struct.unpack_from("<BBBB", data, offset)
    offset += 4

    vocab = []
    for _ in range(vocab_size):
        if offset >= len(data):
            raise ValueError("truncated fingerprint table")
        length = data[offset]
        offset += 1
        if offset + length > len(data):
            raise ValueError("truncated fingerprint table")
        vocab.append(bytes(data[offset:offset + length]).decode("utf-8"))
        offset += length

    profiles = []
    for _ in range(n_profiles):
        if offset + 1 + doc_len > len(data):
            raise ValueError("truncated fingerprint table")
        label = data[offset]
        offset += 1
        profile = list(data[offset:offset + doc_len])
        offset += doc_len
        if any(wid >= vocab_size and wid != _NO_WORD for wid in profile):
            raise ValueError("fingerprint table references unknown word")
        profiles.append((label, profile))

    if offset != len(data):
        raise ValueError("trailing bytes in fingerprint table")

    return {
        "vocab": vocab,
        "profiles": profiles,
        "doc_len": doc_len,
        "threshold": threshold,
    }
