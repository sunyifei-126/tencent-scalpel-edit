# Scalpel Edit · PyTorch 搜索排序项目

[English](README.md) · [方法与公式](docs/method.md) · [输入格式与 LETOR](docs/data.md)

Scalpel Edit 用目标领域的相关性标注调整搜索排序器，同时用一组参考查询约束原有的文档分差。项目在缓存特征上求出排序头的权重增量，用分折验证筛选 BF16 候选，最后导出一个排序头。线上仍然只需计算一次分数。

论文 [The Scalpel Edit: Targeted Weight Editing for LLM Rankers in Tencent Yuanbao Search](https://arxiv.org/abs/2612.40698) · [正文及附录](https://arxiv.org/html/2612.40698v1)

## 项目内有什么

- **排序头编辑（Vertical 2）**。按查询平衡文档对权重，对参考特征做查询内中心化。按问题族做三折验证，在四组回放数据上检查 140 组候选配置。
- **末层编辑（Vertical 1）**。在小型 Transformer 末层中替换八个 SwiGLU 单元，融合两次拟合的排序头增量，并对注意力的值投影矩阵做低秩更新。
- **实验工具**。有序分类预训练、LETOR 转换器、去掉回放惩罚的消融、按问题族配对重采样、[离线交互图](examples/frontier.html)。

## 在 CPU 上运行

使用 Python 3.11 及以上版本、PyTorch 2.4 及以上版本，从项目根目录执行。人工示例可直接生成，无需下载模型和数据集。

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

[示例查询](examples/query.jsonl)包含三个候选文档，每个文档有 12 维特征。人工构造的目标领域更看重第 3 维特征。原来排第二的 `field-test` 在编辑后超过 `guide`。每个查询输出一行 JSON，按编辑后的分数从高到低排列。下方保留四位小数。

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

已有排序模型时，可以缓存每个查询与候选文档的最后一层归一化表示，按[数据契约](docs/data.md)导入排序头和五个阈值，跳过 `pretrain`。用 Python 加载导出结果即可打分。

```python
from pathlib import Path
import torch
from scalpel import Head

head = Head.load(Path("runs/full/edited.pt"))
features = torch.tensor([[0.6, 0.2, 3.2, 0.5] + [0.0] * 8])
print(head(features).tolist())
```

## 检查排序收益与回放约束

用浏览器打开本地的 [frontier.html](examples/frontier.html)，选择 `runs/full/selection.json`。横轴是四组回放数据中最低的 PNR 保留比例，纵轴是主任务的 PNR 增量。拖动阈值，可以查看哪些候选会被淘汰。交互图只读取开发集结果。

```bash
scalpel edit runs/data.jsonl runs/base.pt configs/no_protection.json runs/ablation
scalpel evaluate runs/data.jsonl runs/base.pt runs/ablation/edited.pt
python examples/last_block.py runs/block.pt
python -m pytest -q
```

消融配置将拟合时的回放惩罚系数设为零，保留四组回放检查。将 `runs/ablation/selection.json` 载入交互图，在这次人工实验中，把保留比例从 99.50% 调到 97.00%，通过的配置从 4 组增加到 18 组，选中的更新强度从 0.5 变成 0.75。`last_block.py` 单独运行小型末层实验，保存并重新加载模型，报告五个张量的改动范围。

## 人工数据上的实测结果

在 CPU 上运行，使用 Python 3.12.13、PyTorch 2.15.0 和随机种子 42。PNR 为正负序对比，取值越高越好。只比较同一查询下相关性等级不同的文档对，预测并列时正负两侧各计 0.5。

| 独立测试集 | 有效文档对 | 原始模型 | 去掉回放惩罚 | 完整编辑 |
|---|---:|---:|---:|---:|
| 主任务 | 1,067 | 2.8800 | 3.7422 | 4.0094 |
| 次任务 | 662 | 4.8584 | 6.1957 | 6.5227 |
| 通用查询 | 1,738 | 8.1958 | 8.1958 | 8.2941 |

完整配置有 5 组通过全部筛选，最终回放系数为 5、岭正则系数为 0.3、更新强度为 1。在主任务的 80 条查询上，正确排序得分增加 64、损失 2，净增 62。对 40 个问题族做 1,000 次配对重采样，PNR 增量的 95% 区间为 **[0.751, 1.719]**。通用查询的区间为 **[−0.301, 0.546]**，包含零。人工数据特意引入了领域差异，以上数值只描述这次运行。

## 代码路线与复现范围

1. [数据模块](src/scalpel/data.py)检查查询、问题族和特征维度。[排序头](src/scalpel/head.py)计算有序分数，也提供一个可训练的起点。
2. [求解器](src/scalpel/solver.py)用双精度累积矩阵。[候选选择](src/scalpel/selection.py)汇总各折文档对，选出配置再重新拟合。如果没有配置通过，保留原始模型。
3. [评估模块](src/scalpel/metrics.py)统计并列、得失及每条查询等权的准确率。[命令行](src/scalpel/cli.py)负责保存模型和完整候选结果。
4. [末层模块](src/scalpel/block.py)提供三次拟合。[测试](tests/test_block.py)用有限差分核对注意力值投影的导数，并检查可修改的张量范围。

主流程从冻结特征开始，末层实验采用单头注意力和人工生成的隐状态。验证范围不包括论文中的生产模型、原始查询与标注系统、线上流量实验。公开特征数据接入见 [MQ2007 和 MQ2008](docs/data.md#letor-40)。

[MIT 许可证](LICENSE) · [引用信息](CITATION.cff)
