"""Try three ideas for better accuracy, keeping the network the same size.

    python -m train.fine_tune         about 1.5 hours on a 4-core CPU

Each version adds one idea to the one before it:

    last layer      only the last layer is trained (the recipe of models/real_world.pt)
    + fine-tuning   the last four blocks are trained too
    + augmentation  training photos are also cropped, turned, blurred and relit
    + balancing     rare classes weigh more in training

They train on TrashNet, RealWaste and TACO, and are scored as in
train/real_world.py: for the 657 wide items, five models each score a fifth they
never saw. The winner is picked on validation photos only. Its score on the wide
items comes from picking again inside each fifth, so that the items being scored
never influence the pick.

The blocks before the trained ones stay fixed, so their output is computed once
per photo (and per augmented copy) and reused. That is what makes this feasible
on a CPU. Finished runs are kept in data/fine_tune/ and not repeated.
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from app.model import ARCHS, to_rgb
from train import data
from train.real_world import FOLDS, fit, prepare, taco_part
from train.train import confusion_matrix

CACHE = Path("data/fine_tune")
OUT = Path("results/real_world/accuracy_round.json")
WEIGHTS = Path("models/fine_tuned.pt")
FIRST_TRAINED_BLOCK = 13  # of 17; the blocks before it stay fixed
COPIES = 8  # augmented copies per photo; each epoch uses one of them
EPOCHS = 8
BATCH = 64
VERSIONS = {
    "last layer": None,
    "+ fine-tuning": {"augment": False, "balance": False},
    "+ augmentation": {"augment": True, "balance": False},
    "+ balancing": {"augment": True, "balance": True},
}


class Views(Dataset):
    def __init__(self, paths, transform, copies):
        self.paths, self.transform, self.copies = paths, transform, copies

    def __len__(self):
        return len(self.paths) * self.copies

    def __getitem__(self, i):
        torch.manual_seed(i)  # the same copies every time
        image = to_rgb(Image.open(self.paths[i // self.copies]))
        return self.transform(image)


@torch.inference_mode()
def fixed_part(network, paths, transform, copies) -> torch.Tensor:
    """Output of the fixed blocks, shaped (photo, copy, channels, height, width)."""
    loader = DataLoader(Views(paths, transform, copies), batch_size=BATCH, num_workers=3)
    parts = [network.features[:FIRST_TRAINED_BLOCK](x).half() for x in loader]
    out = torch.cat(parts)
    return out.reshape(len(paths), copies, *out.shape[1:])


def augmentation(weights) -> v2.Compose:
    t = weights.transforms()
    return v2.Compose([
        v2.RandomResizedCrop(224, scale=(0.4, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(30, interpolation=v2.InterpolationMode.BILINEAR),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        v2.RandomApply([v2.GaussianBlur(9, sigma=(0.5, 2.5))], p=0.3),
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(t.mean, t.std),
    ])


class Tail(nn.Module):
    """The trained part of the network, from the first trained block on."""

    def __init__(self, network, head):
        super().__init__()
        self.blocks = copy.deepcopy(network.features[FIRST_TRAINED_BLOCK:])
        self.pool = network.avgpool
        self.classifier = copy.deepcopy(network.classifier)
        self.classifier[-1] = copy.deepcopy(head)

    def forward(self, x):
        return self.classifier(self.pool(self.blocks(x)).flatten(1))


@torch.inference_mode()
def scores(tail, x, idx) -> torch.Tensor:
    """Outputs for the unchanged photos, which are copy 0."""
    tail.eval()
    return torch.cat([tail(x[i, 0].float()) for i in torch.as_tensor(idx).split(256)])


def train_tail(tail, plain, augmented, y, train, val, *, augment, balance):
    """Train from the last-layer solution; keep the epoch with the best validation loss."""
    torch.manual_seed(0)
    train = torch.as_tensor(train)
    weight = None
    if balance:
        weight = 1 / torch.bincount(y[train], minlength=len(data.CLASSES)).float()
        weight *= len(data.CLASSES) / weight.sum()
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(
        [
            {"params": [*tail.blocks.parameters(), *tail.classifier[:-1].parameters()],
             "lr": 1e-4},
            {"params": tail.classifier[-1].parameters(), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS * -(-len(train) // BATCH)
    )
    best_loss = nn.functional.cross_entropy(scores(tail, plain, val), y[val], weight).item()
    best_state, best_epoch = copy.deepcopy(tail.state_dict()), 0
    for epoch in range(1, EPOCHS + 1):
        # Batch statistics stay fixed: only dropout switches to training mode.
        tail.eval()
        tail.classifier[2].train()
        for i in train[torch.randperm(len(train))].split(BATCH):
            source = augmented if augment else plain  # plain holds the photo and its mirror
            x = source[i, torch.randint(source.shape[1], (len(i),))].float()
            optimizer.zero_grad()
            loss_fn(tail(x), y[i]).backward()
            optimizer.step()
            schedule.step()
        loss = nn.functional.cross_entropy(scores(tail, plain, val), y[val], weight).item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = copy.deepcopy(tail.state_dict())
    tail.load_state_dict(best_state)
    return tail, best_epoch


def macro_recall(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Average of each class's recall, so every class counts the same."""
    return float(np.mean([(predicted[truth == c] == c).mean() for c in np.unique(truth)]))


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / "setup.pt").exists():
        torch.save(prepare().__dict__, CACHE / "setup.pt")
    s = torch.load(CACHE / "setup.pt", weights_only=False)
    sets = [s["trashnet"], s["realwaste"], s["taco"]]
    starts = np.cumsum([0, *(len(p.y) for p in sets)])[:3]
    y = torch.cat([p.y for p in sets])
    truth = y.numpy()

    build, weights = ARCHS["large"]
    network = build(weights=weights).eval()
    if not (CACHE / "fixed.pt").exists():
        print("Computing the fixed blocks' output...", flush=True)
        paths = [p for photos in sets for p in photos.paths]
        t = weights.transforms()
        plain = fixed_part(network, paths, t, 1)
        mirrored = fixed_part(network, paths, v2.Compose([t, v2.RandomHorizontalFlip(1.0)]), 1)
        torch.save(
            {
                "plain": torch.cat([plain, mirrored], dim=1),
                "augmented": fixed_part(network, paths, augmentation(weights), COPIES),
            },
            CACHE / "fixed.pt",
        )
    fixed = torch.load(CACHE / "fixed.pt", mmap=True)
    plain, augmented = fixed["plain"], fixed["augmented"]

    wide, fold = s["wide"], s["fold"]
    tn_train, tn_val, tn_test = s["trashnet_split"]
    rw_train, rw_val, rw_test = s["realwaste_split"]
    shots, wide_all = s["shots"] + starts[2], wide + starts[2]

    def run(name: str, taco_idx: np.ndarray) -> dict:
        """Train all four versions on one choice of TACO items."""
        path = CACHE / f"run-{name}.pt"
        if path.exists():
            return torch.load(path, weights_only=False)
        parts = [(sets[0], tn_train, tn_val), (sets[1], rw_train, rw_val),
                 taco_part(sets[2], s["image"], taco_idx)]
        train = np.concatenate([tr + o for (_, tr, _), o in zip(parts, starts)])
        vals = [va + o for (_, _, va), o in zip(parts, starts)]
        head = fit(parts)
        result = {}
        for version, options in VERSIONS.items():
            start = time.time()
            tail, epoch = Tail(network, head).eval(), None
            if options:
                tail, epoch = train_tail(
                    tail, plain, augmented, y, train, np.concatenate(vals), **options
                )
            predicted = scores(tail, plain, np.arange(len(y))).argmax(1).numpy()
            score = float(np.mean([macro_recall(truth[v], predicted[v]) for v in vals]))
            result[version] = {
                "validation": score, "epoch": epoch, "predicted": predicted,
                "state": tail.state_dict() if name == "final" else None,
            }
            print(f"{name}, {version}: validation {score:.1%}, best epoch {epoch}, "
                  f"{time.time() - start:.0f} s", flush=True)
        torch.save(result, path)
        return result

    final = run("final", wide[~s["lookalike"]])
    folds = [run(f"fold{k}", wide[fold != k]) for k in range(FOLDS)]
    pick = lambda r: max(VERSIONS, key=lambda v: r[v]["validation"])
    winner = pick(final)

    def out_of_fold(choose) -> np.ndarray:
        predicted = np.empty(len(wide), dtype=int)
        for k, r in enumerate(folds):
            predicted[fold == k] = r[choose(r)]["predicted"][wide_all[fold == k]]
        return predicted

    image = s["image"][wide]
    members = [np.flatnonzero(image == i) for i in np.unique(image)]
    rng = np.random.default_rng(0)
    resamples = [
        np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for _ in range(2000)
    ]
    before = out_of_fold(lambda r: "last layer") == truth[wide_all]

    def describe_wide(predicted) -> dict:
        right = predicted == truth[wide_all]
        change = [right[i].mean() - before[i].mean() for i in resamples]
        return {
            "wide_accuracy": round(float(right.mean()), 4),
            "wide_change_95_percent_interval": [
                round(float(v), 4) for v in np.percentile(change, [2.5, 97.5])
            ],
            "wide_recall": recall(truth[wide_all], predicted),
            "wide_confusion_matrix": confusion_matrix(truth[wide_all], predicted).tolist(),
        }

    def recall(t, p) -> dict:
        return {c: round(float((p[t == i] == i).mean()), 4) for i, c in enumerate(data.CLASSES)}

    def describe(version) -> dict:
        p = final[version]["predicted"]
        tn, rw = tn_test, rw_test + starts[1]
        return {
            "validation_score": round(final[version]["validation"], 4),
            "fold_validation_scores": [round(r[version]["validation"], 4) for r in folds],
            "best_epoch": final[version]["epoch"],
            "shot_list_correct": int((p[shots] == truth[shots]).sum()),
            **describe_wide(out_of_fold(lambda r: version)),
            "trashnet_test_accuracy": round(float((p[tn] == truth[tn]).mean()), 4),
            "trashnet_test_recall": recall(truth[tn], p[tn]),
            "realwaste_test_accuracy": round(float((p[rw] == truth[rw]).mean()), 4),
        }

    results = {
        "picked_on_validation": winner,
        "picked_in_each_fold": [pick(r) for r in folds],
        "wide_score_of_the_picking_procedure": describe_wide(out_of_fold(pick)),
        "versions": {v: describe(v) for v in VERSIONS},
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    tail = Tail(network, network.classifier[-1])
    tail.classifier[-1] = nn.Linear(tail.classifier[-1].in_features, len(data.CLASSES))
    tail.load_state_dict(final[winner]["state"])
    for i, block in enumerate(tail.blocks):
        network.features[FIRST_TRAINED_BLOCK + i] = block
    network.classifier = tail.classifier
    torch.save(
        {"arch": "large", "classes": data.CLASSES, "state_dict": network.state_dict()}, WEIGHTS
    )
    for v, r in results["versions"].items():
        print(f"{v:<16} validation {r['validation_score']:.1%}, shot list "
              f"{r['shot_list_correct']}/{len(shots)}, wide {r['wide_accuracy']:.1%}, "
              f"TrashNet test {r['trashnet_test_accuracy']:.1%}")
    print(f"Picked on validation: {winner}. Saved {OUT} and {WEIGHTS}")


if __name__ == "__main__":
    main()
