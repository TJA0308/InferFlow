"""Measure how much a plain random split would inflate the test score.

    python -m train.compare_splits

Trains the last layer on 8 grouped splits and 8 random ones and compares the
test accuracy. Settings are fixed to what training chose; nothing is tuned here.
"""

import json
from pathlib import Path

import numpy as np
import torch

from app.model import ARCHS
from train import data
from train.train import GROUP_THRESHOLD, backbone_features, train_head

SEEDS = range(8)
WEIGHT_DECAY = 1.0


def main() -> None:
    root = data.download(Path("data"))
    files, labels = zip(*data.list_images(root))
    build, weights = ARCHS["large"]
    pooled, x = backbone_features(
        build(weights=weights), weights.transforms(), [root / f for f in files]
    )
    x = x.clone()
    y = torch.tensor([data.CLASSES.index(c) for c in labels])
    grouped = data.group_similar(pooled.numpy(), list(labels), GROUP_THRESHOLD)
    alone = list(range(len(labels)))  # every photo its own group: a random split

    results = {}
    for name, groups in [("grouped", grouped), ("random", alone)]:
        scores = []
        for seed in SEEDS:
            splits = np.array(data.split_by_group(list(labels), groups, seed))
            tr, va, te = (torch.from_numpy(np.flatnonzero(splits == s)) for s in data.SPLITS)
            head, _, _ = train_head(x[tr], y[tr], x[va], y[va], WEIGHT_DECAY, seed)
            scores.append((head(x[te]).argmax(1) == y[te]).float().mean().item())
        results[name] = {
            "mean": round(float(np.mean(scores)), 4),
            "std": round(float(np.std(scores, ddof=1)), 4),
            "test_accuracy": [round(s, 4) for s in scores],
        }
        print(f"{name}: {np.mean(scores):.1%} (std {np.std(scores, ddof=1):.1%})")
    out = Path("results/model/split_comparison.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
