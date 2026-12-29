"""Exercise the five-tensor path on artificial cached sequences."""

import argparse
from pathlib import Path

import torch

from scalpel.block import Activations, FinalBlock, edit_block


def pool(n, labeled):
    coordinates = torch.randn(n, 5, 16)
    lengths = torch.randint(2, 6, (n,))
    x = coordinates[torch.arange(n), lengths - 1]
    grades = (
        torch.bucketize(x[:, 0] + 0.4 * x[:, 1], torch.tensor([-0.7, 0.0, 0.7]))
        if labeled
        else None
    )
    vertical = x[:, 0] > -0.35
    time = x[:, 1] > 0
    conditions = torch.stack(
        [
            vertical,
            vertical & time,
            vertical & ~time,
            vertical & (x[:, 2] > 0.8),
            vertical & (x[:, 2] < -0.8),
            vertical & (x[:, 3] < -1.2),
            vertical & (x[:, 4] > 0),
        ],
        1,
    )
    return Activations(
        coordinates,
        lengths,
        (4,) * (n // 4),
        conditions,
        grades,
        tuple(i % 2 == 1 for i in range(n // 4)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = FinalBlock().bfloat16().float()
    fit, ref, held = pool(48, True), pool(32, False), pool(16, True)
    edited, ids = edit_block(base, fit, ref)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(edited.bfloat16().state_dict(), args.output)
    restored = FinalBlock()
    restored.load_state_dict(torch.load(args.output, weights_only=True))
    before = base.state_dict()
    changed = {
        name: int((p != before[name]).sum())
        for name, p in restored.state_dict().items()
        if not torch.equal(p, before[name])
    }
    with torch.no_grad():
        old = base(held.tokens, held.lengths)
        new = restored(held.tokens, held.lengths)
        assert torch.isfinite(new).all()
        print("Units", ids.tolist())
        print("Changed coordinates", changed)
        print("First held-out query", old[:4].tolist(), new[:4].tolist())


if __name__ == "__main__":
    main()
