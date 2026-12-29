"""Evaluation always uses exported weights and satisfaction scores, including ties."""

import torch

from .head import satisfaction


def pair_credit(scores, hi, lo):
    gap = scores[..., hi] - scores[..., lo]
    return (gap > 0).double() + 0.5 * (gap == 0).double()


def pnr(credit, total):
    """Equation 3. None means no graded pairs, infinity means no negative credit."""
    if not total:
        return None
    return credit / (total - credit) if credit < total else float("inf")


def panel_counts(queries, weights, cuts):
    """Compare a matrix of exported heads, chunking long query collections."""
    points = torch.zeros(len(weights), dtype=torch.float64)
    total = 0
    for start in range(0, len(queries), 32):
        chunk = queries[start : start + 32]
        x = torch.cat([q.x for q in chunk]).float()
        # Use the same dot-product reduction as Head.latent, even at score ties.
        batch = max(1, 2_000_000 // x.numel())
        scores = torch.cat(
            [satisfaction((w.float()[:, None] * x).sum(-1), cuts) for w in weights.split(batch)]
        )
        offset = 0
        for q in chunk:
            hi, lo = q.pairs()
            points += pair_credit(scores, hi + offset, lo + offset).sum(1)
            total += len(hi)
            offset += len(q.docs)
    return points, total


def paired_bootstrap(counts, draws, seed):
    """Paired resampling at family granularity. Recompute pooled ratios per draw."""
    if not draws:
        return None
    if draws < 0 or not counts:
        raise ValueError("need positive draws and nonempty families")
    data = torch.tensor(list(counts.values()), dtype=torch.float64)
    rng = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(0, draws, 256):
        idx = torch.randint(len(data), (min(256, draws - i), len(data)), generator=rng)
        before, after, n = data[idx].sum(1).unbind(1)
        ok = (n > before) & (n > after)
        samples.append((after[ok] / (n - after)[ok]) - (before[ok] / (n - before)[ok]))
    x = torch.cat(samples)
    interval = (
        torch.quantile(x, torch.tensor([0.025, 0.975], dtype=x.dtype)).tolist()
        if len(x)
        else None
    )
    return {"draws": draws, "finite_draws": len(x), "delta_pnr_95": interval}


def compare(base, edited, queries, draws=0, seed=42):
    before = after = gain = loss = 0.0
    n = 0
    means = []
    families = {}
    for q in queries:
        hi, lo = q.pairs()
        a = pair_credit(base(q.x), hi, lo)
        b = pair_credit(edited(q.x), hi, lo)
        left, right = a.sum().item(), b.sum().item()
        gain += (b - a).clamp_min(0).sum().item()
        loss += (a - b).clamp_min(0).sum().item()
        before += left
        after += right
        n += len(a)
        if len(a):
            means.append([left / len(a), right / len(a)])
        bucket = families.setdefault(q.family, [0.0, 0.0, 0])
        bucket[0] += left
        bucket[1] += right
        bucket[2] += len(a)
    macro = torch.tensor(means, dtype=torch.float64).mean(0).tolist() if means else [None, None]
    return {
        "queries": len(queries),
        "families": len(families),
        "pairs": n,
        "base_pnr": pnr(before, n),
        "edit_pnr": pnr(after, n),
        "credit_gained": gain,
        "credit_lost": loss,
        "base_query_accuracy": macro[0],
        "edit_query_accuracy": macro[1],
        "bootstrap": paired_bootstrap(families, draws, seed),
    }
