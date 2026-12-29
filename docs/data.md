# Data contract

[Quick start](../README.md) · [Method](method.md)

## Cached features

Use UTF-8 JSON Lines with one query per line. This example shows two documents of width three.

```json
{"role":"primary","query":"q7-b","family":"q7","weight":1.0,"documents":[{"id":"A","grade":3,"features":[0.2,0.9,0.7]},{"id":"B","grade":1,"features":[0.5,0.1,0.0]}]}
```

- `query` is a nonempty unique string. `family` groups rewrites of the same question and defaults to `query`. Keep true rewrites together across both target collections. A family crossing any other partition triggers an error.
- `documents` must be nonempty. Preserve incoming retrieval order before judging candidates. Each `id` is a distinct string within that query. Each `features` vector has the same positive width $d$ across the file and contains finite numbers.
- `grade` is an integer from 0 to 3, with 3 best. Omit it for reference and prediction. Equal grades generate no pair. Singletons and all-equal lists are permitted but contribute no supervised pairs.
- `weight` is an optional positive query weight for the target fit, default 1. The evaluation counts every eligible pair once.
- `rank` accepts just `query` and `documents` with `id` and `features`. See [query.jsonl](../examples/query.jsonl). Ties preserve input order. Use the same encoder, pooling and feature order as in the base head.

| Role | Used by | Demo queries |
|---|---|---:|
| `pretrain` | Optional ordinal initialization | 128 |
| `reference` | Unlabeled replay penalty | 96 |
| `primary`, `secondary` | Family folds and final refit | 72, 48 |
| `replay_a` through `replay_d` | Four separate labeled validation checks | 64 each |
| `test_primary`, `test_secondary` | Held-out target evaluation | 80, 48 |
| `general` | Held-out general check | 128 |

The edit command requires the reference, both development collections and all four replay panels. Supply enough distinct target families for every fold and include eligible pairs in every training partition. Evaluation needs at least one test role. Training and editing work without any test rows. The parser validates every row in the supplied file. Keep held-out records in a separate file if desired.

## Import a head

For a linear readout with five increasing thresholds, save the original BF16 weight vector and FP32 thresholds. Use a local trusted tensor file with the two keys below. For a scalar bias $b$, subtract $b$ from all thresholds to absorb it. Verify that the imported head reproduces base scores on a small batch before editing.

```python
from pathlib import Path
import torch
from scalpel import Head

state = torch.load("ranker_head.pt", map_location="cpu", weights_only=True)
weight = state["weight"].reshape(-1).to(torch.bfloat16)  # [d]
cuts = state["cuts"].reshape(5).float()                   # [5]
Head(weight, cuts).export(Path("runs/base.pt"))
```

The package expects CPU tensors. The exported `edited.pt` stores just `weight` and `cuts`. Given `[n, d]` FP32 feature rows, the returned scores have shape `[n]` and lie in [0, 5]. Final-block checkpoints from `last_block.py` use `FinalBlock.load_state_dict` and a different input contract.

## LETOR 4.0

Use the supervised **QueryLevelNorm** version of MQ2007 or MQ2008 from [Microsoft Research](https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/letor-4-0/). Obtain it separately under the provider's terms. Point the converter at a single fold containing `train.txt`, `vali.txt` and `test.txt`.

```bash
scalpel letor data/MQ2007/Fold1 runs/mq.jsonl --seed 42
scalpel pretrain runs/mq.jsonl runs/mq-base.pt
python -c 'import json, pathlib; p = pathlib.Path("configs/vertical2.json"); print(json.dumps(dict(json.loads(p.read_text()), top10=1)))' > runs/mq-grid.json
scalpel edit runs/mq.jsonl runs/mq-base.pt runs/mq-grid.json runs/mq
scalpel evaluate runs/mq.jsonl runs/mq-base.pt runs/mq/edited.pt
```

The converter reads relevance 0–2, `qid`, one-based feature indices 1–46 and `#docid = ...`. Missing sparse features default to zero. Unjudged rows, NULL feature values, duplicate query-document pairs and shared query IDs between splits are rejected. Each query ID forms one family.

The seed shuffles queries and document order. There is no trusted original retrieval position, so the example disables top-ten weighting. A 20-query cycle splits training into 8 base, 4 reference, 5 primary and 3 secondary queries. Validation is divided across four panels. Test is divided across the three held-out roles. All divisions keep entire queries intact. These are proxy domains for exercising the protocol. The 46 hand-crafted features replace hidden representations. Results are specific to this split and metric. The repository contains no benchmark data. The conversion path was tested with artificial records in the same text format.
