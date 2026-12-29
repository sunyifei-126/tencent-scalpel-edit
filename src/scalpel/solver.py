"""Direct edits in a scaled coordinate system. Linear solves run in FP64."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .head import Head


def center(x):
    return x - x.mean(0, keepdim=True)


def solve(gram: Tensor, rhs: Tensor, ridge: float) -> Tensor:
    """Equation 4, scalar ridge added to the diagonal, no explicit inverse."""
    if not 0 < ridge < math.inf:
        raise ValueError("ridge must be finite and positive")
    system = gram.clone()
    system.diagonal().add_(ridge)
    lower = torch.linalg.cholesky(system)
    return torch.cholesky_solve(rhs.reshape(len(gram), -1), lower).reshape_as(rhs)


@dataclass
class Statistics:
    scale: Tensor
    gram: Tensor
    rhs: Tensor
    replay: Tensor

    def delta(self, p: float, r: float) -> Tensor:
        if not 0 <= p < math.inf or not 0 < r < math.inf:
            raise ValueError("invalid replay or ridge multiplier")
        matrix = self.gram + p * self.replay
        shift = r * float(matrix.diagonal().mean())
        if shift == 0:
            return torch.zeros_like(self.scale)
        return solve(matrix, self.rhs, shift) / self.scale


def statistics(head: Head, target, reference, top10: float = 1.5):
    """Build query-balanced sufficient statistics from training rows only."""
    if not target or not reference or not 0 < top10 < math.inf:
        raise ValueError("target, reference and a positive top-ten weight required")
    width = head.weight.numel()
    if any(q.x.shape[1] != width for q in [*target, *reference]):
        raise ValueError("feature width differs from the head")
    scale = (
        (sum(q.x.double().square().sum(0) for q in target) / sum(len(q.x) for q in target))
        .sqrt()
        .clamp_min(1e-6)
    )
    gram = torch.zeros(width, width, dtype=torch.float64)
    rhs = torch.zeros_like(scale)
    replay = torch.zeros_like(gram)
    total = 0.0
    for q in target:
        hi, lo = q.pairs()
        if not hi.numel():
            continue
        x = q.x.double()
        diff = x[hi] - x[lo]
        f = diff / scale
        margin = (q.grades[hi] - q.grades[lo]).clamp_max(2)
        b = (margin - diff @ head.weight.double()).clamp_min(0)
        # Document rows are in incoming retrieval order. Satisfied pairs stay in F.
        weights = torch.ones_like(b)
        weights[(hi < 10) | (lo < 10)] = top10
        weights = weights * (q.weight / weights.sum())
        gram.addmm_(f.T, weights[:, None] * f)
        rhs += f.T @ (weights * b)
        total += q.weight
    if total == 0:
        raise ValueError("no unequal-grade target pairs")
    for q in reference:
        p = center(q.x.double() / scale)
        replay.addmm_(p.T, p)
    return Statistics(scale, gram / total, rhs / total, replay / sum(len(q.x) for q in reference))


def export_weight(base: Head, delta: Tensor, strength: float):
    if delta.shape != base.weight.shape or not 0 <= strength <= 1:
        raise ValueError("invalid update shape or strength")
    result = (base.weight.double() + strength * delta.double()).to(torch.bfloat16)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite BF16 export")
    return result
