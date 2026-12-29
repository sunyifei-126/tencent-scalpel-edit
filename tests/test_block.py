import pytest
import torch

from scalpel.block import Activations, FinalBlock, compress, edit_block, normalize, value_basis

torch.set_num_threads(1)


def test_compression_preserves_both_sides():
    a = torch.tensor([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, -1.0]], dtype=torch.float64)
    rhs = torch.tensor([1.0, 2.0, 1.0], dtype=a.dtype)
    op, y = compress(a, rhs)
    assert op.size(0) == 2
    torch.testing.assert_close(op.T @ op, a.T @ a)
    torch.testing.assert_close(op.T @ y, a.T @ rhs)


def test_value_features_match_finite_differences():
    torch.manual_seed(4)
    block = FinalBlock(10, 16).double().requires_grad_(False)
    x = torch.randn(5, 4, 10, dtype=torch.float64)
    lens = torch.tensor([4, 3, 2, 1, 4])
    basis, features = value_basis(block, x, lens, 3)
    step = torch.randn(3, 10, dtype=x.dtype)
    update = basis.T @ step
    eps = 1e-5
    block.value.weight.add_(update * eps)
    high = block.states(x, lens)[0]
    block.value.weight.sub_(update * 2 * eps)
    low = block.states(x, lens)[0]
    torch.testing.assert_close(
        (high - low) / (2 * eps), (features * step).sum((1, 2)), rtol=1e-5, atol=1e-8
    )
    assert torch.linalg.matrix_rank(update) <= 3


def test_rms_sensitivity_of_new_output_column():
    torch.manual_seed(52)
    x = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(8, dtype=x.dtype)
    e = v / v.square().sum()
    rho = (x.square().mean(1) + 1e-6).sqrt()
    z = normalize(x) @ v
    actual = torch.autograd.grad(z.sum(), x)[0] @ e
    expected = 1 / rho - z * (x @ e) / (8 * rho.square())
    torch.testing.assert_close(actual, expected)


def test_five_tensor_boundary_and_padding():
    torch.manual_seed(23)
    base = FinalBlock(12, 18).double()
    snapshot = {k: v.clone() for k, v in base.state_dict().items()}
    lens = torch.tensor([2, 1, 4, 3] * 4)
    x = torch.randn(16, 4, 12, dtype=torch.float64)
    flags = torch.randint(0, 2, (16, 7))
    target = Activations(x, lens, (4,) * 4, flags, torch.tensor([3, 2, 1, 0] * 4))
    ref = Activations(x.flip(0), lens, (4,) * 4, flags)
    edited, ids = edit_block(base, target, ref, rank=3)
    assert len(set(ids.tolist())) == 8
    fixed = torch.tensor([i for i in range(18) if i not in ids])
    torch.testing.assert_close(edited.down.weight[:, fixed], base.down.weight[:, fixed])
    for layer in ("gate", "up"):
        assert torch.equal(
            getattr(edited, layer).weight[fixed], getattr(base, layer).weight[fixed]
        )
    assert torch.linalg.matrix_rank(edited.value.weight - base.value.weight, atol=1e-9) <= 3
    assert {k for k, v in edited.state_dict().items() if not torch.equal(v, snapshot[k])} == {
        "gate.weight",
        "up.weight",
        "down.weight",
        "value.weight",
        "weight",
    }
    assert all(torch.equal(v, snapshot[k]) for k, v in base.state_dict().items())
    y = x.clone()
    y[torch.arange(4)[None, :] >= lens[:, None]] = 1000
    torch.testing.assert_close(edited(x, lens), edited(y, lens))
    no_v, _ = edit_block(base, target, ref, value_scale=0)
    assert torch.equal(no_v.value.weight, base.value.weight)
    with pytest.raises(ValueError):
        edit_block(base, ref, ref)
