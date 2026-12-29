# Scalpel Edit · Search ranking in PyTorch

[简体中文](README.zh-CN.md) · [Method and equations](docs/method.md) · [Data and LETOR](docs/data.md)

Scalpel Edit adapts a search ranker to a target domain while preserving relative scores on reference queries. Fit a correction on cached document features, compare rounded candidate heads on held-out folds, then export one scoring vector. Serving uses the same scoring function as before.

Paper · [The Scalpel Edit: Targeted Weight Editing for LLM Rankers in Tencent Yuanbao Search](https://arxiv.org/abs/2612.40698) · [Full text and appendices](https://arxiv.org/html/2612.40698v1)

## What's included

- **Direct Head Edit** (Vertical 2). Query-balanced margin fitting, query-centered replay, three family folds, four replay checks and 140 BF16 settings.
- **Last-block editing** (Vertical 1). A compact Transformer block with eight replacement SwiGLU units, a blended readout and a low-rank change to the attention value projection.
- **Experiments**. An ordinal base trainer, a local LETOR converter, a replay ablation, paired family bootstrap intervals and an offline [selection plot](examples/frontier.html).

## Run on CPU

From the source tree with Python 3.11+ and PyTorch 2.4+. The artificial example needs no model or dataset downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
scalpel demo runs/data.jsonl
scalpel pretrain runs/data.jsonl runs/base.pt
scalpel edit runs/data.jsonl runs/base.pt configs/vertical2.json runs/full
scalpel evaluate runs/data.jsonl runs/base.pt runs/full/edited.pt
scalpel rank runs/base.pt runs/full/edited.pt examples/query.jsonl
```

The example query has three candidates with 12 features each. The field test starts below the guide. The target domain puts more weight on feature index 2, which changes the order. The CLI emits one JSON object per query, sorted by edited score. Rounded example output follows.

```json
{
  "query": "trail-shoes",
  "ranking": [
    {"id": "field-test", "base": 4.1330, "edited": 4.5541},
    {"id": "guide", "base": 4.3635, "edited": 4.3409},
    {"id": "catalog", "base": 3.6443, "edited": 3.4466}
  ]
}
```

For an existing ranker, cache the final normalized representation for each query-document pair. Supply its readout and five cutpoints using [the data contract](docs/data.md). Skip `pretrain` in that case.

```python
from pathlib import Path
import torch
from scalpel import Head

head = Head.load(Path("runs/full/edited.pt"))
features = torch.tensor([[0.6, 0.2, 3.2, 0.5] + [0.0] * 8])
print(head(features).tolist())
```

## Inspect the trade-off

Open [frontier.html](examples/frontier.html) locally and choose `runs/full/selection.json`. The horizontal axis shows the weakest replay panel relative to its baseline. The vertical axis shows the change in primary positive-to-negative ratio (PNR). Adjust the retention threshold to see which settings survive. The preview reads only development results.

```bash
scalpel edit runs/data.jsonl runs/base.pt configs/no_protection.json runs/ablation
scalpel evaluate runs/data.jsonl runs/base.pt runs/ablation/edited.pt
python examples/last_block.py runs/block.pt
python -m pytest -q
```

The ablation sets the fitting penalty to zero and retains the four selection checks. The last command before the tests runs a separate small last-block experiment and reloads the five edited tensors.

### Measured on artificial queries

CPU, Python 3.12.13, PyTorch 2.15.0, seed 42. Each PNR pools unequal-grade document pairs within exact queries and gives half credit to a score tie. Higher is better.

| Held-out panel | Pairs | Base | Zero replay penalty | Full edit |
|---|---:|---:|---:|---:|
| Primary | 1,067 | 2.8800 | 3.7422 | 4.0094 |
| Secondary | 662 | 4.8584 | 6.1957 | 6.5227 |
| General | 1,738 | 8.1958 | 8.1958 | 8.2941 |

Five of 140 settings passed. The selected edit used replay 5, ridge 0.3 and strength 1. On 80 held-out primary queries it gained 64 units of pair credit and lost 2. Resampling 40 families together gave a 95% interval of **[0.751, 1.719]** for the PNR change over 1,000 paired draws. The general interval **[−0.301, 0.546]** includes zero. These numbers describe this synthetic run only. The feature generator deliberately introduces a domain shift.

## Code map and scope

1. [Data](src/scalpel/data.py) checks query identities, family boundaries and feature alignment. [Head](src/scalpel/head.py) implements ordinal scoring and a small warm start.
2. [Solver](src/scalpel/solver.py) accumulates the fit in FP64. [Selection](src/scalpel/selection.py) pools out-of-fold pair counts and refits one candidate or keeps the base.
3. [Metrics](src/scalpel/metrics.py) measures the exported score, including ties, regressions and equal-query accuracy. [CLI](src/scalpel/cli.py) writes the checkpoint and the full grid.
4. [Final block](src/scalpel/block.py) exposes the three component fits. [Tests](tests/test_block.py) compare the value Jacobian with finite differences and check the five-tensor boundary.

The main path starts at frozen features. The last-block example uses a small single attention head and artificial cached states. The production backbone, query mix, labeler and online comparisons in the paper are outside the measured scope. For a public feature benchmark, see [MQ2007 and MQ2008](docs/data.md#letor-40).

[MIT](LICENSE) · [Citation metadata](CITATION.cff)
