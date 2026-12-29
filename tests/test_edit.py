import json
import math

import pytest
import torch

from scalpel.cli import json_text
from scalpel.data import PANELS, Query
from scalpel.head import Head
from scalpel.metrics import compare, paired_bootstrap, panel_counts, pnr
from scalpel.selection import choose, qualifies
from scalpel.solver import center, export_weight, statistics


def head(w):
    return Head(torch.tensor(w, dtype=torch.bfloat16), torch.arange(-2.0, 3.0))


def query(x, grades=None):
    return Query(
        "q",
        "f",
        tuple(str(i) for i in range(len(x))),
        torch.tensor(x).float(),
        torch.tensor(grades) if grades is not None else None,
    )


def test_center_equals_mean_pair_penalty():
    x = torch.tensor([[1.0, 3.0], [2.0, 7.0], [0.0, 8.0]], dtype=torch.float64)
    diff = x[:, None] - x[None, :]
    torch.testing.assert_close(
        center(x).T @ center(x), torch.einsum("ijd,ijh->dh", diff, diff) / (2 * len(x))
    )


def test_scaled_system_matches_augmented_least_squares():
    model = head([1.0, 0.0])
    q = query([[4, 2], [1, 4], [1, 2]], [3, 0, 2])
    ref = query([[1, 0], [3, 1], [4, 2]])
    s = statistics(model, [q], [ref])
    # Pairs 0-1 and 0-2 satisfy their (capped) margins, but must stay in the matrix.
    x = q.x.double()
    a = torch.tensor([[1.0, -1, 0], [1.0, 0, -1], [0, -1, 1]], dtype=torch.float64)
    scale = x.square().mean(0).sqrt()
    f = (a @ x) / scale / math.sqrt(3)
    p = center(ref.x.double()) / scale / math.sqrt(3)
    ridge = 0.3 * (f.square().sum() + 5 * p.square().sum()) / 2
    design = torch.cat([f, math.sqrt(5) * p, torch.eye(2, dtype=torch.float64) * ridge.sqrt()])
    b = torch.zeros(8, dtype=torch.float64)
    b[2] = 2 / math.sqrt(3)
    expected = torch.linalg.lstsq(design, b).solution / scale
    torch.testing.assert_close(s.delta(5, 0.3), expected)
    shifted = query((ref.x + torch.tensor([8, -5])).tolist())
    torch.testing.assert_close(statistics(model, [q], [shifted]).replay, s.replay)


def test_margin_cap_equal_grades_and_zero_signal():
    model = head([0.0])
    s = statistics(model, [query([[1], [0], [0]], [3, 0, 0])], [query([[1], [1]])])
    assert s.delta(0, 1).item() == pytest.approx(1.0)
    same = query([[2], [2]], [3, 0])
    assert statistics(model, [same], [same]).delta(5, 1).item() == 0
    with pytest.raises(ValueError, match="no unequal"):
        statistics(model, [query([[1], [0]], [0, 0])], [same])


def test_fragmented_top_ten_weights():
    model = head([0.0])
    q = query([[1]] * 10 + [[3], [1]], [1] * 10 + [0, 1])
    # Ten pairs touch the top ten and one does not.
    s = statistics(model, [q], [q], top10=2)
    assert s.scale.item() > 0
    q2 = query([[1]] * 10 + [[3], [2]], [1] * 10 + [0, 1])
    s2 = statistics(model, [q2], [q2], top10=2)
    assert (s2.rhs * s2.scale).item() == pytest.approx((-40 - 1) / 21)


def test_rounding_and_saturated_ties():
    base = head([1.0])
    rounded = export_weight(base, torch.tensor([1e-4]), 1.0)
    assert rounded.dtype == torch.bfloat16 and torch.equal(base.weight, rounded)
    q = query([[101], [100]], [3, 1])
    assert base.latent(q.x)[0] > base.latent(q.x)[1]
    points, total = panel_counts([q], rounded[None, :], base.cuts)
    assert total == 1 and points.tolist() == [0.5]
    assert compare(base, base, [q])["edit_pnr"] == 1
    assert json.loads(json_text([pnr(2, 2), pnr(0, 0), pnr(0, 2)])) == ["inf", None, 0]


def test_macro_and_micro_credit_and_bootstrap():
    a, b = head([1.0]), head([-1.0])
    report = compare(a, b, [query([[3], [2], [1]], [2, 1, 0]), query([[1], [2]], [3, 1])], 50)
    assert report["base_pnr"] == 3 and report["base_query_accuracy"] == 0.5
    assert report["credit_gained"] == 1 and report["credit_lost"] == 3
    # Both queries share a family, so the paired interval is a point.
    assert report["bootstrap"]["delta_pnr_95"] == pytest.approx([-8 / 3] * 2)
    assert paired_bootstrap({"q": [0, 1, 1]}, 10, 42)["finite_draws"] == 0


def test_all_panels_and_fallback():
    before = {"primary": 2, "secondary": 4, **dict.fromkeys(PANELS, 10)}
    rows = [
        {**before, "primary": 5, "replay_d": 9.94},
        {**before, "primary": 3, "replay_a": 9.95},
        {**before, "primary": 6, "secondary": 3},
    ]
    assert choose(before, rows, 0.995) == 1
    assert choose(before, rows, 1.0) is None
    assert not qualifies(before, before, 0.99)
    assert qualifies({**before, "replay_a": math.inf}, rows[1], 0)
    with pytest.raises(ValueError, match="eligible"):
        qualifies(before, {**rows[0], "secondary": None}, 0.5)
