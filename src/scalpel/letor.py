"""Convert one local supervised MQ2007 or MQ2008 QueryLevelNorm fold."""

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from .data import PANELS, TEST

# Approximate 40/20/25/15% role mix for the training split, in a 20-query cycle.
TRAIN = ("pretrain", "reference", "primary", "secondary") * 3 + (
    "pretrain",
    "pretrain",
    "pretrain",
    "pretrain",
    "pretrain",
    "reference",
    "primary",
    "primary",
)


def decode(line):
    body, _, comment = line.partition("#")
    grade, qid, *pairs = body.split()
    if grade not in {"0", "1", "2"} or not qid.startswith("qid:") or not qid[4:].isdigit():
        raise ValueError("need supervised relevance and qid")
    match = re.search(r"\bdocid\s*=\s*(\S+)", comment)
    if not match or not pairs:
        raise ValueError("features and #docid required")
    x = [0.0] * 46
    seen = set()
    for pair in pairs:
        key, value = pair.split(":")
        index, v = int(key), float(value)
        if index in seen or not 1 <= index <= len(x) or not math.isfinite(v):
            raise ValueError("invalid LETOR feature")
        x[index - 1] = v
        seen.add(index)
    return qid[4:], {"id": match[1], "features": x, "grade": int(grade)}


def convert(fold: Path, output: Path, seed=42):
    rng = random.Random(seed)
    rows = []
    seen = set()
    counts = defaultdict(int)
    for split, cycle in (("train", TRAIN), ("vali", PANELS), ("test", TEST)):
        source = fold / (split + ".txt")
        if source.resolve() == output.resolve():
            raise ValueError("keep input and output files separate")
        data = defaultdict(dict)
        with source.open(encoding="utf-8") as handle:
            for n, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    qid, doc = decode(line)
                    if qid in seen or doc["id"] in data[qid]:
                        raise ValueError("overlapping split or repeated document")
                    data[qid][doc["id"]] = doc
                except ValueError as exc:
                    raise ValueError(f"{source.name} line {n}: {exc}") from exc
        if len(data) < (6 if split == "train" else len(cycle)):
            raise ValueError(f"too few queries in {split}")
        seen.update(data)
        qids = sorted(data)
        rng.shuffle(qids)
        for i, qid in enumerate(qids):
            role = cycle[i % len(cycle)]
            counts[role] += 1
            docs = [data[qid][key] for key in sorted(data[qid])]
            # Remove any signal from label-dependent row order before top-ten weighting.
            rng.shuffle(docs)
            if role == "reference":
                for doc in docs:
                    del doc["grade"]
            rows.append({"role": role, "query": qid, "family": qid, "documents": docs})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row), file=handle)
    return dict(counts)
