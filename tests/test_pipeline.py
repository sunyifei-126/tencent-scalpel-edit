import json
from pathlib import Path

import pytest
import torch

from scalpel.cli import edit, evaluate, pretrain, rank
from scalpel.data import ROLES, TEST, folds, read, synthetic
from scalpel.head import Head
from scalpel.letor import convert, decode
from scalpel.selection import select

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True, scope="module")
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_pipeline(tmp_path):
    path = tmp_path / "queries.jsonl"
    base = tmp_path / "base.pt"
    output = tmp_path / "fit"
    cfg = ROOT / "configs" / "vertical2.json"
    synthetic(path)
    loss = pretrain(path, base, 100)
    assert loss["initial_bce"] > loss["last_bce"]
    report = edit(path, base, cfg, output)
    assert report["evaluated"] == 140
    assert 0 < report["qualified"] < 140
    deployed = output / "edited.pt"
    new = Head.load(deployed)
    old = Head.load(base)
    assert torch.equal(new.cuts, old.cuts) and new.weight.dtype == torch.bfloat16
    assert (new.weight != old.weight).sum().item() == report["changed_weights"] > 0
    results = evaluate(path, base, deployed, 50, 42)
    assert results["test_primary"]["families"] == 40
    assert results["general"]["bootstrap"]["draws"] == 50
    row = next(rank(base, deployed, ROOT / "examples" / "query.jsonl"))
    assert row["query"] == "trail-shoes"
    assert len(row["ranking"]) == 3
    scores = [d["edited"] for d in row["ranking"]]
    assert scores == sorted(scores, reverse=True)
    groups = read(path)
    for role in TEST:
        del groups[role]
    again, summary = select(old, groups, json.loads(cfg.read_text()))
    assert torch.equal(new.weight, again.weight)
    assert summary == json.loads((output / "selection.json").read_text())
    with pytest.raises(ValueError, match="separate"):
        edit(path, deployed, cfg, output)


def test_family_scope(tmp_path):
    p = tmp_path / "mini.jsonl"

    def row(role, qid, group):
        return (
            json.dumps(
                {
                    "role": role,
                    "query": qid,
                    "family": group,
                    "documents": [{"id": "a", "grade": 1, "features": [1.0]}],
                }
            )
            + "\n"
        )

    a = row("primary", "a", "q")
    p.write_text(a + row("secondary", "b", "q") + row("secondary", "c", "p"))
    data = read(p)
    partition = folds(data, 2, 42)
    assert set(partition) == {"q", "p"} and partition["q"] != partition["p"]
    p.write_text(a + row("test_primary", "b", "q"))
    with pytest.raises(ValueError, match="overlap"):
        read(p)
    p.write_text(a + a)
    with pytest.raises(ValueError, match="duplicate"):
        read(p)


@pytest.mark.parametrize(
    "line",
    [
        "-1 qid:9 1:1 #docid = z",
        "1 qid:9 1:NULL #docid = z",
        "1 qid:9 1:0 1:1 #docid = a",
        "1 qid:9 47:0 #docid = x",
    ],
)
def test_invalid_letor(line):
    with pytest.raises(ValueError):
        decode(line)


def test_supervised_letor(tmp_path):
    for source, first in [("train", 1), ("vali", 21), ("test", 41)]:
        (tmp_path / (source + ".txt")).write_text(
            "".join(
                f"{i} qid:{q} 1:0.2 46:{i / 2} #docid = gx-{q}-{i} inc = 1\n"
                for q in range(first, first + 20)
                for i in range(3)
            )
        )
    dest = tmp_path / "train.jsonl"
    assert set(convert(tmp_path, dest)) == set(ROLES)
    g = read(dest)
    assert g["reference"][0].grades is None
    assert len(g["pretrain"]) == 8 and g["pretrain"][0].x.shape == (3, 46)
    assert g["general"][0].x[:, 45].sum().item() == 1.5
    (tmp_path / "vali.txt").write_text((tmp_path / "train.txt").read_text())
    with pytest.raises(ValueError, match="overlapping"):
        convert(tmp_path, dest)
