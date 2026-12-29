"""The deployed model has one scoring vector and five fixed cutpoints."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def satisfaction(z: Tensor, cuts: Tensor):
    """Equation 1. Keep the subtraction to reproduce finite-precision ties."""
    return 5 - torch.sigmoid(cuts - z.unsqueeze(-1)).sum(-1)


class Head(nn.Module):
    def __init__(self, weight: Tensor, cuts: Tensor):
        super().__init__()
        if (
            weight.ndim != 1
            or not weight.numel()
            or cuts.shape != (5,)
            or not torch.isfinite(weight).all()
            or not torch.isfinite(cuts).all()
            or not (cuts[1:] > cuts[:-1]).all()
        ):
            raise ValueError("need a finite weight vector and five increasing cutpoints")
        self.register_buffer("weight", weight.detach().clone())
        self.register_buffer("cuts", cuts.detach().float().clone())

    def latent(self, x: Tensor):
        if x.shape[-1] != self.weight.numel():
            raise ValueError("input width does not match head")
        return (x.float() * self.weight.float()).sum(-1)

    def forward(self, x: Tensor):
        return satisfaction(self.latent(x), self.cuts)

    def export(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return cls(state["weight"], state["cuts"])


def train_base(queries, epochs=100):
    """Small ordinal warm start for users without an existing ranking head."""
    if not queries or epochs < 1:
        raise ValueError("base training requires labeled queries and positive epoch count")
    x = torch.cat([q.x for q in queries]).float()
    grades = torch.cat([q.grades for q in queries]).float()
    w = nn.Parameter(torch.zeros(x.size(1)))
    first = nn.Parameter(torch.tensor(-2.0))
    gaps = nn.Parameter(torch.full((4,), 0.5))
    opt = torch.optim.AdamW([w, first, gaps], lr=0.04)

    def cutpoints():
        return first + F.pad((F.softplus(gaps) + 0.01).cumsum(0), (1, 0))

    # Sum of five binary ordinal targets equals a grade mapped to [0,5].
    target = (grades[:, None] * 5 / 3 - torch.arange(5)).clamp(0, 1)
    losses = []
    for _ in range(epochs):
        loss = F.binary_cross_entropy_with_logits((x @ w)[:, None] - cutpoints(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return Head(w.to(torch.bfloat16), cutpoints()), {
        "initial_bce": losses[0],
        "last_bce": losses[-1],
    }
