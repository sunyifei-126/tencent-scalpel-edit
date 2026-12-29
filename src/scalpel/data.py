"""Query-level records with frozen, candidate-aligned features."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

TARGETS = ("primary", "secondary")
PANELS = ("replay_a", "replay_b", "replay_c", "replay_d")
TEST = ("test_primary", "test_secondary", "general")
ROLES = ("pretrain", "reference", *TARGETS, *PANELS, *TEST)


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identifiers must be nonempty strings")
    return value


@dataclass(frozen=True)
class Query:
    name: str
    family: str
    docs: tuple[str, ...]
    x: Tensor
    grades: Tensor | None = None
    weight: float = 1.0

    def __post_init__(self):
        for value in (self.name, self.family, *self.docs):
            identifier(value)
        if not self.docs or len(self.docs) != len(set(self.docs)):
            raise ValueError("each query needs distinct document IDs")
        if (
            self.x.ndim != 2
            or len(self.x) != len(self.docs)
            or not self.x.shape[1]
            or not self.x.is_floating_point()
            or not torch.isfinite(self.x).all()
        ):
            raise ValueError("expected finite floating features [documents, width]")
        if self.grades is not None and (
            self.grades.shape != (len(self.docs),)
            or self.grades.dtype != torch.long
            or not ((self.grades >= 0) & (self.grades <= 3)).all()
        ):
            raise ValueError("expected one integer grade in 0..3 per document")
        if not 0 < self.weight < math.inf:
            raise ValueError("weight must be finite and positive")

    def pairs(self):
        """All higher/lower index pairs within this exact query."""
        if self.grades is None:
            raise ValueError("grades required for preference pairs")
        return torch.where(self.grades[:, None] > self.grades[None, :])


def parse(row, *, labeled=True):
    docs = row["documents"]
    if not isinstance(docs, list) or not docs:
        raise ValueError("empty document list")
    if labeled and any(type(d["grade"]) is not int for d in docs):
        raise ValueError("grades must be integers")
    return Query(
        row["query"],
        row.get("family", row["query"]),
        tuple(d["id"] for d in docs),
        torch.tensor([d["features"] for d in docs], dtype=torch.float32),
        torch.tensor([d["grade"] for d in docs]) if labeled else None,
        float(row.get("weight", 1.0)),
    )


def read(path: Path):
    """Keep related rewrites in the same partition. Primary and secondary share folds."""
    groups = {r: [] for r in ROLES}
    families = {}
    seen = set()
    width = None
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                role = row["role"]
                if role not in groups:
                    raise ValueError(f"unrecognized role {role}")
                q = parse(row, labeled=role != "reference")
                partition = "development" if role in TARGETS else role
                if families.setdefault(q.family, partition) != partition:
                    raise ValueError("family overlap across partitions")
                if q.name in seen:
                    raise ValueError("duplicate query ID")
                seen.add(q.name)
                if width is None:
                    width = q.x.shape[1]
                if q.x.shape[1] != width:
                    raise ValueError("inconsistent feature width")
                groups[role].append(q)
            except (ValueError, TypeError, KeyError, RuntimeError) as error:
                raise ValueError(f"line {n}: {error}") from error
    if width is None:
        raise ValueError("empty dataset")
    return groups


def folds(groups, count, seed):
    """Assign each question family to a single development fold."""
    families = sorted({q.family for role in TARGETS for q in groups[role]})
    if not 2 <= count <= len(families):
        raise ValueError("need at least one target family per fold and at least two folds")
    random.Random(seed).shuffle(families)
    return {family: i % count for i, family in enumerate(families)}


def synthetic(path: Path, seed=42):
    """Two specialist views, unlabeled replay features and separate graded checks."""
    rng = torch.Generator().manual_seed(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    quotas = {
        "pretrain": 128,
        "reference": 96,
        "primary": 72,
        "secondary": 48,
        **dict.fromkeys(PANELS, 64),
        "test_primary": 80,
        "test_secondary": 48,
        "general": 128,
    }
    with path.open("w", encoding="utf-8") as out:
        for role, n in quotas.items():
            for i in range(n):
                count = 5 + i % 4
                raw = torch.randn(count, 12, generator=rng)
                x = raw.clone()
                specialist = role in (*TARGETS, "test_primary", "test_secondary")
                if not specialist:
                    x[:, 2] *= 0.13
                if role in PANELS:
                    x[:, 3 + PANELS.index(role)] *= 1.5
                # Specialist queries put more importance on feature 2.
                relevance = x[:, 0] + 0.45 * x[:, 1] + 0.15 * x[:, 3]
                if specialist:
                    relevance += (
                        x[:, 2] * (1.1 if role.endswith("primary") else 0.7) + 0.25 * x[:, 4]
                    )
                score = relevance + 0.65 * torch.randn(count, generator=rng)
                grades = torch.bucketize(score, torch.tensor([-0.8, 0.0, 0.8]))
                docs = []
                for j, features in enumerate(x):
                    d = {"id": f"d{j}", "features": features.tolist()}
                    if role != "reference":
                        d["grade"] = grades[j].item()
                    docs.append(d)
                row = {
                    "role": role,
                    "query": f"{role}-{i}",
                    "family": f"{role}-f{i // 2}",
                    "documents": docs,
                }
                print(json.dumps(row), file=out)
    return quotas
