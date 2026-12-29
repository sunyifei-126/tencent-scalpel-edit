"""Small last-block experiment for Vertical 1, Appendix A.

Input rows are cached sequences entering the final Transformer block. The code
computes only the final valid query position, which reads all valid keys.
"""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .head import satisfaction
from .solver import center, solve


@dataclass
class Activations:
    tokens: Tensor  # [records, sequence, width], hidden states before the last block
    lengths: Tensor  # [records], right padding
    sizes: tuple[int, ...]  # consecutive document counts per query
    conditions: Tensor  # [records, 7], gate supervision used only in calibration
    grades: Tensor | None = None
    hard: tuple[bool, ...] | None = None

    def __post_init__(self):
        x = self.tokens
        if (
            x.ndim != 3
            or not self.sizes
            or sum(self.sizes) != len(x)
            or any(n < 1 for n in self.sizes)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("invalid sequences or query boundaries")
        if (
            self.lengths.shape != (len(x),)
            or self.lengths.dtype != torch.long
            or (self.lengths < 1).any()
            or (self.lengths > x.size(1)).any()
        ):
            raise ValueError("invalid sequence lengths")
        if (
            self.conditions.shape != (len(x), 7)
            or not ((self.conditions == 0) | (self.conditions == 1)).all()
        ):
            raise ValueError("seven binary condition columns required")
        if self.grades is not None and (
            self.grades.shape != (len(x),)
            or self.grades.dtype != torch.long
            or not ((self.grades >= 0) & (self.grades <= 3)).all()
        ):
            raise ValueError("invalid grades")
        if self.hard is not None and len(self.hard) != len(self.sizes):
            raise ValueError("one source flag per query required")


def normalize(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class FinalBlock(nn.Module):
    """Single-head causal attention, residual SwiGLU, scaled RMSNorm and readout."""

    def __init__(self, width=16, hidden=32):
        super().__init__()
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.gamma = nn.Parameter(torch.ones(width))
        self.weight = nn.Parameter(torch.randn(width) / math.sqrt(width))
        self.register_buffer("cuts", torch.arange(-2.0, 3.0))

    def states(self, tokens, lengths, values=None):
        x = normalize(tokens)
        row = torch.arange(len(x), device=x.device)
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        logits = (self.k(x) * self.q(x[row, lengths - 1])[:, None]).sum(-1) / math.sqrt(
            x.size(-1)
        )
        probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        v = self.value(x) if values is None else values
        skip = tokens[row, lengths - 1] + self.out((probs[..., None] * v).sum(1))
        ff = normalize(skip)
        unit = F.silu(self.gate(ff)) * self.up(ff)
        residual = skip + self.down(unit)
        h = normalize(residual) * self.gamma
        return h @ self.weight, h, ff, unit, residual

    def forward(self, tokens, lengths):
        z = self.states(tokens, lengths)[0]
        return satisfaction(z, self.cuts)


def centered(x, sizes):
    return torch.cat([center(group) for group in x.split(sizes)])


def supervised(batch):
    if batch.grades is None:
        raise ValueError("graded target records required")
    pairs = []
    base = 0
    flags = batch.hard or (False,) * len(batch.sizes)
    for group, hard in zip(batch.grades.split(batch.sizes), flags, strict=True):
        hi, lo = torch.where(group[:, None] > group[None, :])
        pairs.extend(
            (base + i, base + j, int(hard)) for i, j in zip(hi.tolist(), lo.tolist(), strict=True)
        )
        base += len(group)
    if not pairs:
        raise ValueError("need unequal grades")
    hi, lo, source = torch.tensor(pairs).T
    incidence = torch.zeros(len(hi), base, dtype=torch.float64)
    incidence[torch.arange(len(hi)), hi] = 1
    incidence[torch.arange(len(lo)), lo] = -1
    margin = (batch.grades[hi] - batch.grades[lo]).clamp_max(2).double()
    return incidence, margin, source


def source_weights(source, ratio):
    weights = (
        torch.where(source == 0, float(ratio), 1.0).double() / torch.bincount(source)[source]
    )
    return weights / weights.sum()


def primal(features, b, u, incidence, weights, reference_sizes, mu, ridge):
    """Scaled head or joint solve. Multiple right-hand sides share one factorization."""
    n = incidence.size(1)
    scale = features[:n].square().mean(0).sqrt().clamp_min(1e-6)
    f = incidence @ (features[:n] / scale)
    p = centered(features[n:] / scale, reference_sizes)
    gram = f.T @ (weights[:, None] * f)
    penalty = ridge * gram.diagonal().mean().item()
    if penalty <= 0:
        raise ValueError("degenerate supervised features")
    rhs = f.T @ (weights[:, None] * b) + mu * p.T @ u / len(p)
    return solve(gram + mu * p.T @ p / len(p), rhs, penalty) / scale[:, None]


def compress(operator, target):
    """Appendix A.2. Preserve both normal-equation terms up to numerical tolerance."""
    vals, vecs = torch.linalg.eigh(operator.T @ operator)
    valid = vals > 1e-10 * vals.max().clamp_min(1e-12)
    u = vecs[:, valid].T
    root = vals[valid].sqrt()
    return root[:, None] * u, (u @ (operator.T @ target)) / root


def value_basis(model, tokens, lengths, rank):
    """Trace-balanced second moments of final and other valid token sensitivities."""
    with torch.enable_grad():
        x = normalize(tokens).detach()
        v = model.value(x).detach().requires_grad_(True)
        z = model.states(tokens, lengths, v)[0]
        g = torch.autograd.grad(z.sum(), v)[0]
    pos = torch.arange(x.size(1))[None, :]
    moment = torch.zeros(x.size(-1), x.size(-1), dtype=x.dtype)
    for mask in (pos == lengths[:, None] - 1, pos < lengths[:, None] - 1):
        part = g[mask].T @ g[mask]
        moment += part / part.trace().clamp_min(1e-18)
    scale = model.value.weight.square().sum(0).mean().sqrt()
    directions = torch.linalg.eigh(moment).eigenvectors[:, -rank:].T * scale
    jac = torch.einsum("rtk,rtd->rkd", g @ directions.T, x)
    return directions, jac


def value_edit(features, incidence, weights, discrepancy, reference_sizes):
    n = incidence.size(1)
    op, y = compress(
        incidence * weights.sqrt()[:, None], weights.sqrt() * discrepancy.clamp(-1, 1)
    )
    f = features.flatten(1)
    design = torch.cat([op @ f[:n], centered(f[n:], reference_sizes)])
    rhs = F.pad(y, (0, len(f) - n))
    gram = design @ design.T
    ridge = gram.diagonal().mean().item()
    if ridge == 0:
        return torch.zeros_like(features[0])
    coef = (design.T @ solve(gram, rhs, ridge)).clamp(-0.05, 0.05)
    return coef.view_as(features[0]) * (5 / coef.norm().clamp_min(5))


@torch.no_grad()
def edit_block(
    base: FinalBlock,
    target: Activations,
    reference: Activations,
    *,
    rank=4,
    pcs=6,
    value_scale=1.0,
):
    """Fit five tensors on a small CPU calibration pool. Returns an independent FP64 model.

    The caller controls export rounding and should evaluate the entire edited model.
    """
    m = deepcopy(base).cpu().double().requires_grad_(False)
    d = m.weight.numel()
    if not (0 <= pcs <= d and 1 <= rank <= d and m.gate.out_features >= 8):
        raise ValueError("check PCA width, value rank and number of available units")
    a, margin, source = supervised(target)
    n = a.size(1)
    tokens = torch.cat([target.tokens, reference.tokens]).double()
    lengths = torch.cat([target.lengths, reference.lengths])
    z, h, x, act, res = m.states(tokens, lengths)
    gap = margin - a @ z[:n]
    w = source_weights(source, 4)
    sizes = reference.sizes
    head = primal(h, gap.relu()[:, None], z[n:, None] * 0, a, w, sizes, 10, 0.1).flatten()

    # Replace eight small-energy contributions, then restore what their removal lost.
    energy = act.square().mean(0) * m.down.weight.square().sum(0)
    ids = energy.argsort(stable=True)[:8]
    removed = res - act[:, ids] @ m.down.weight[:, ids].T
    conditions = torch.cat([target.conditions, reference.conditions]).double()
    labels = F.pad(conditions, (1, 0), value=1)
    gram = x.T @ x / len(x)
    probes = solve(gram, x.T @ labels / len(x), 0.1 * gram.diagonal().mean().item())
    gates = torch.cat([probes[:, :1], 8 * (probes[:, 1:] - 0.5 * probes[:, :1])], dim=1)
    pc = torch.linalg.svd(center(x[:n]), full_matrices=False).Vh[:pcs].T
    basis = torch.cat([pc, probes, torch.ones(d, 1, dtype=x.dtype) / math.sqrt(d)], 1)
    v = m.weight * m.gamma
    if v.square().sum() == 0:
        raise ValueError("zero readout")
    direction = v / v.square().sum()
    rho = (removed.square().mean(1) + 1e-6).sqrt()
    reduced = removed @ v / rho
    kappa = 1 / rho - reduced * (removed @ direction) / (d * rho.square())
    psi = torch.einsum("n,nj,nb->njb", kappa, F.silu(x @ gates), x @ basis).flatten(1)
    restore = z - reduced
    pair = a @ restore[:n]
    b = torch.stack([pair, pair + gap], dim=1)
    u = centered(restore[n:], sizes)[:, None].expand(-1, 2)
    joint = primal(torch.cat([h, psi], 1), b, u, a, source_weights(source, 1), sizes, 1, 1).mean(
        1
    )

    # Linearize V at the untouched block. Install all edits only after all fits.
    directions, jac = value_basis(m, tokens, lengths, rank)
    coef = value_edit(jac, a, w, gap, sizes)
    m.weight.add_((head + joint[:d]) / 2)
    m.gate.weight[ids] = gates.T
    m.up.weight[ids] = joint[d:].reshape(8, -1) @ basis.T
    m.down.weight[:, ids] = direction[:, None].expand(-1, 8)
    m.value.weight.add_(value_scale * directions.T @ coef)
    return m, ids
