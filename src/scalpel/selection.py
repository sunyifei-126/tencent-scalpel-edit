"""Out-of-fold replay-constrained selection following the Vertical 2 protocol."""

import itertools
import math
from dataclasses import asdict, dataclass

import torch

from .data import PANELS, TARGETS, folds
from .head import Head
from .metrics import panel_counts, pnr
from .solver import export_weight, statistics


@dataclass(frozen=True)
class Choice:
    replay: float
    ridge: float
    strength: float


def grid(cfg):
    settings = [
        Choice(*v) for v in itertools.product(cfg["replay"], cfg["ridge"], cfg["strength"])
    ]
    if not settings or len(set(settings)) != len(settings):
        raise ValueError("need distinct settings in a nonempty grid")
    if any(
        not (0 <= s.replay < math.inf and 0 < s.ridge < math.inf and 0 < s.strength <= 1)
        for s in settings
    ):
        raise ValueError("invalid grid")
    return settings


def candidates(stats, base, settings):
    """Reuse solves across strengths. Row zero is the unmodified export."""
    out = [base.weight]
    updates = {}
    for s in settings:
        key = s.replay, s.ridge
        if key not in updates:
            updates[key] = stats.delta(*key)
        out.append(export_weight(base, updates[key], s.strength))
    return torch.stack(out)


def qualifies(before, after, retention):
    if not 0 <= retention <= 1:
        raise ValueError("retention must be between zero and one")
    if any(before[k] is None or after[k] is None for k in (*TARGETS, *PANELS)):
        raise ValueError("each evaluation panel needs eligible pairs")
    return (
        after["primary"] > before["primary"]
        and after["secondary"] >= before["secondary"]
        and (retention == 0 or all(after[k] >= retention * before[k] for k in PANELS))
    )


def choose(before, rows, retention):
    """The first maximum in grid order wins. None means keep the base."""
    good = [i for i, row in enumerate(rows) if qualifies(before, row, retention)]
    return max(good, key=lambda i: rows[i]["primary"], default=None)


def select(base, groups, cfg):
    if base.weight.dtype != torch.bfloat16:
        raise ValueError("round the baseline head to BF16 before selection")
    roles = (*TARGETS, *PANELS)
    settings = grid(cfg)
    mapping = folds({k: groups[k] for k in TARGETS}, cfg["folds"], cfg["seed"])
    # Every independent replay query also appears in just one validation fold.
    for panel in PANELS:
        for i, family in enumerate(sorted({q.family for q in groups[panel]})):
            if family in mapping:
                raise ValueError("replay and development families must be disjoint")
            mapping[family] = i % cfg["folds"]
    credit = {r: torch.zeros(1 + len(settings), dtype=torch.float64) for r in roles}
    totals = dict.fromkeys(roles, 0)
    training = [q for r in TARGETS for q in groups[r]]
    for fold in range(cfg["folds"]):
        fit = [q for q in training if mapping[q.family] != fold]
        stats = statistics(base, fit, groups["reference"], cfg["top10"])
        weights = candidates(stats, base, settings)
        for r in roles:
            held = [q for q in groups[r] if mapping[q.family] == fold]
            points, count = panel_counts(held, weights, base.cuts)
            credit[r] += points
            totals[r] += count

    def results(i):
        return {r: pnr(credit[r][i].item(), totals[r]) for r in roles}

    before = results(0)
    rows = [results(i + 1) for i in range(len(settings))]
    threshold = cfg["retention"]
    index = choose(before, rows, threshold)
    selected = None if index is None else settings[index]
    if selected is None:
        edited = Head(base.weight, base.cuts)
    else:
        refit = statistics(base, training, groups["reference"], cfg["top10"])
        delta = refit.delta(selected.replay, selected.ridge)
        edited = Head(export_weight(base, delta, selected.strength), base.cuts)

    path = []
    for s, row in zip(settings, rows, strict=True):
        path.append(
            {"setting": asdict(s), "pnr": row, "passes": qualifies(before, row, threshold)}
        )
    report = {
        "selected": asdict(selected) if selected else None,
        "qualified": sum(r["passes"] for r in path),
        "evaluated": len(path),
        "changed_weights": int((edited.weight != base.weight).sum()),
        "base_pnr": before,
        "selected_pnr": before if index is None else rows[index],
        "pairs": totals,
        "retention": threshold,
        "grid": path,
    }
    return edited, report
