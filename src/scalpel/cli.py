"""Search ranking with replay-constrained direct edits."""

import argparse
import json
from pathlib import Path

import torch

from .data import TEST, parse, read, synthetic
from .head import Head, train_base
from .letor import convert
from .metrics import compare
from .selection import select


def json_text(obj):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and x == float("inf"):
            return "inf"
        return x

    return json.dumps(clean(obj), ensure_ascii=False, allow_nan=False)


def pretrain(data, output, epochs):
    model, loss = train_base(read(data)["pretrain"], epochs)
    model.export(output)
    return loss


def edit(data, base, config, output):
    cfg = json.loads(config.read_text())
    groups = read(data)
    path = output / "edited.pt"
    if base.resolve() == path.resolve():
        raise ValueError("keep the base and edited files separate")
    model = Head.load(base)
    edited, report = select(model, groups, cfg)
    edited.export(path)
    restored = Head.load(path)
    if not torch.equal(restored.weight, edited.weight) or not torch.equal(
        restored.cuts, model.cuts
    ):
        raise RuntimeError("export check failed")
    (output / "selection.json").write_text(json_text(report) + "\n")
    return {k: v for k, v in report.items() if k != "grid"}


def evaluate(data, base, edited, draws, seed):
    groups = read(data)
    original, new = Head.load(base), Head.load(edited)
    if not torch.equal(original.cuts, new.cuts):
        raise ValueError("cutpoints changed")
    panels = {k: compare(original, new, groups[k], draws, seed) for k in TEST if groups[k]}
    if not panels:
        raise ValueError("at least one held-out test panel required")
    if "general" in panels:
        check = panels["general"]
        a, b = check["base_pnr"], check["edit_pnr"]
        check["passes_absolute_0.03_drop"] = None if a is None else b >= a - 0.03
    return panels


def rank(base, edited, requests):
    original, new = Head.load(base), Head.load(edited)
    with requests.open(encoding="utf-8") as f:
        for line in f:
            q = parse(json.loads(line), labeled=False)
            before, after = original(q.x), new(q.x)
            order = after.argsort(descending=True, stable=True).tolist()
            yield {
                "query": q.name,
                "ranking": [
                    {"id": q.docs[i], "base": before[i].item(), "edited": after[i].item()}
                    for i in order
                ],
            }


def main():
    p = argparse.ArgumentParser(description="Scalpel Edit for search rankers on CPU")
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="Generate artificial feature lists")
    demo.add_argument("path", type=Path)
    demo.add_argument("--seed", type=int, default=42)
    letor = sub.add_parser("letor", help="Convert an MQ2007 or MQ2008 QueryLevelNorm fold")
    letor.add_argument("fold", type=Path)
    letor.add_argument("output", type=Path)
    letor.add_argument("--seed", type=int, default=42)
    fit = sub.add_parser("pretrain", help="Train a small ordinal head")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--epochs", type=int, default=100)
    tune = sub.add_parser("edit", help="Select, refit and export a BF16 head")
    test = sub.add_parser("evaluate", help="Compare held-out predictions and bootstrap families")
    predict = sub.add_parser("rank", help="Rank new feature lists")
    for cmd in (tune, test, predict):
        if cmd is not predict:
            cmd.add_argument("data", type=Path)
        cmd.add_argument("base", type=Path)
        if cmd is not tune:
            cmd.add_argument("edited", type=Path)
    tune.add_argument("config", type=Path)
    tune.add_argument("output", type=Path)
    test.add_argument("--draws", type=int, default=1000)
    test.add_argument("--seed", type=int, default=42)
    predict.add_argument("requests", type=Path)
    args = vars(p.parse_args())
    torch.set_num_threads(1)
    cmd = args.pop("cmd")
    if cmd == "rank":
        for row in rank(**args):
            print(json_text(row))
    else:
        actions = {
            "demo": synthetic,
            "letor": convert,
            "pretrain": pretrain,
            "edit": edit,
            "evaluate": evaluate,
        }
        print(json_text(actions[cmd](**args)))


if __name__ == "__main__":
    main()
