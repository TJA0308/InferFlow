"""Retrain the last layer of MobileNetV3 on TrashNet and evaluate it.

    python -m train.train                          train, then score the test set
    python -m train.train --own-photos own_photos  score your own photos instead

Everything before the last layer stays frozen, so each photo's input to that
layer never changes. We compute it once, then training the layer takes seconds.

Validation photos pick the weight decay and the stopping point. Test photos are
scored once, at the end, and never influence a choice.
"""

import argparse
import copy
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torchvision import models

from train import data

ARCHS = {
    "small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
}
# Photos at least this similar are treated as possibly the same object. Chosen by
# looking at pairs: above ~0.84 most show the same object, near 0.80 most don't.
GROUP_THRESHOLD = 0.82
WEIGHT_DECAYS = [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]
MAX_EPOCHS = 200
PATIENCE = 20
BATCH = 64


def read_image(path: Path) -> Image.Image:
    # Phones store rotation as metadata; apply it so photos aren't sideways.
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


@torch.inference_mode()
def backbone_features(model, transform, paths, flip=False):
    """Return (pooled, penultimate) features for every photo.

    `penultimate` is what the last layer sees. `pooled` is one stage earlier and
    describes appearance more generally, so it is used to find similar photos.
    """
    model.eval()
    pooled, penultimate = [], []
    for start in range(0, len(paths), BATCH):
        x = torch.stack([transform(read_image(p)) for p in paths[start : start + BATCH]])
        if flip:
            x = x.flip(-1)
        p = model.avgpool(model.features(x)).flatten(1)
        pooled.append(p)
        penultimate.append(model.classifier[:-1](p))
    return torch.cat(pooled), torch.cat(penultimate)


def train_head(x, y, x_val, y_val, weight_decay, seed):
    """Train one linear layer; return it at its best validation loss."""
    torch.manual_seed(seed)
    head = nn.Linear(x.shape[1], len(data.CLASSES))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        for idx in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss_fn(head(x[idx]), y[idx]).backward()
            optimizer.step()
        with torch.inference_mode():
            val_loss = loss_fn(head(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    head.load_state_dict(best_state)
    return head, best_loss, best_epoch


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Rows are the true class, columns the predicted class."""
    matrix = np.zeros((len(data.CLASSES),) * 2, dtype=int)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def summarize(matrix: np.ndarray) -> dict:
    total, correct = matrix.sum(axis=1), matrix.diagonal()
    found = matrix.sum(axis=0)
    return {
        "photos": int(matrix.sum()),
        "accuracy": round(float(correct.sum() / matrix.sum()), 4),
        "per_class": {
            c: {
                "photos": int(total[i]),
                "recall": round(float(correct[i] / total[i]), 4) if total[i] else None,
                "precision": round(float(correct[i] / found[i]), 4) if found[i] else None,
            }
            for i, c in enumerate(data.CLASSES)
        },
        "confusion_matrix": matrix.tolist(),
    }


def write_confusion_csv(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["true \\ predicted", *data.CLASSES])
        for c, row in zip(data.CLASSES, matrix.tolist()):
            w.writerow([c, *row])


def print_report(title: str, matrix: np.ndarray) -> None:
    print(f"\n{title}: {matrix.diagonal().sum()}/{matrix.sum()} correct "
          f"({matrix.diagonal().sum() / matrix.sum():.1%})")
    print("true \\ predicted " + "".join(f"{c:>10}" for c in data.CLASSES))
    for c, row in zip(data.CLASSES, matrix):
        print(f"{c:<17}" + "".join(f"{n:>10}" for n in row))


def train(args) -> None:
    root = data.download(args.data)
    files, labels = zip(*data.list_images(root))
    paths = [root / f for f in files]
    y = torch.tensor([data.CLASSES.index(c) for c in labels])

    # Group with the large network whichever one we train, so that both are
    # scored on the same split.
    build, weights = ARCHS["large"]
    print("Grouping similar photos...")
    pooled, _ = backbone_features(build(weights=weights), weights.transforms(), paths)
    groups = data.group_similar(pooled.numpy(), list(labels), GROUP_THRESHOLD)
    splits = np.array(data.split_by_group(list(labels), groups, args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    data.write_split(args.out / "split.csv", files, labels, groups, splits)

    build, weights = ARCHS[args.arch]
    model = build(weights=weights)
    print("Computing features...")
    _, x = backbone_features(model, weights.transforms(), paths)
    _, x_flip = backbone_features(model, weights.transforms(), paths, flip=True)
    x, x_flip = x.clone(), x_flip.clone()  # leave inference mode so we can train
    tr, va, te = (torch.from_numpy(np.flatnonzero(splits == s)) for s in data.SPLITS)
    # Mirrored copies double the training photos. Validation and test stay as is.
    x_train, y_train = torch.cat([x[tr], x_flip[tr]]), torch.cat([y[tr], y[tr]])

    tried = []
    for wd in WEIGHT_DECAYS:
        head, loss, epoch = train_head(x_train, y_train, x[va], y[va], wd, args.seed)
        acc = (head(x[va]).argmax(1) == y[va]).float().mean().item()
        print(f"weight decay {wd:g}: val loss {loss:.4f}, val accuracy {acc:.1%}, epoch {epoch}")
        tried.append((loss, wd, acc, epoch, head))
    loss, wd, val_acc, epoch, head = min(tried, key=lambda t: t[0])

    model.classifier[-1] = head
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"arch": args.arch, "classes": data.CLASSES, "state_dict": model.state_dict()},
        args.weights,
    )

    with torch.inference_mode():
        matrix = confusion_matrix(y[te], head(x[te]).argmax(1))
    write_confusion_csv(args.out / "confusion_matrix.csv", matrix)
    metrics = {
        "model": f"mobilenet_v3_{args.arch}, last layer retrained",
        "split": {s: int((splits == s).sum()) for s in data.SPLITS},
        "groups": len(set(groups)),
        "group_threshold": GROUP_THRESHOLD,
        "seed": args.seed,
        "chosen_on_validation": {
            "weight_decay": wd, "epoch": epoch,
            "val_loss": round(loss, 4), "val_accuracy": round(val_acc, 4),
        },
        "test": summarize(matrix),
        "environment": {
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
        },
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print_report("Test set", matrix)
    print(f"\nSaved {args.weights} and {args.out}/")


def load_model(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    build, weights = ARCHS[checkpoint["arch"]]
    model = build(num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), weights.transforms()


def score_own_photos(args) -> None:
    """Score photos stored as own_photos/<class>/<anything>.jpg."""
    found = [
        (p, i)
        for i, c in enumerate(data.CLASSES)
        for p in sorted((args.own_photos / c).glob("*"))
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not found:
        raise SystemExit(f"No .jpg or .png photos in {args.own_photos}/<class>/")
    everything = sum(p.is_file() for p in args.own_photos.rglob("*"))
    if everything > len(found):
        print(f"Skipped {everything - len(found)} files: only .jpg and .png files inside "
              "a class folder count (convert iPhone .heic photos first)")
    paths, truth = zip(*found)
    model, transform = load_model(args.weights)
    _, x = backbone_features(model, transform, paths)
    with torch.inference_mode():
        confidence, predicted = model.classifier[-1](x).softmax(1).max(1)
    for path, t, p, c in zip(paths, truth, predicted.tolist(), confidence.tolist()):
        mark = "ok   " if t == p else "WRONG"
        print(f"{mark} {path.parent.name}/{path.name}: {data.CLASSES[p]} ({c:.0%})")
    matrix = confusion_matrix(truth, predicted)
    print_report("Your own photos", matrix)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "own_photos.json").write_text(
        json.dumps(summarize(matrix), indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/model"))
    parser.add_argument("--weights", type=Path, default=Path("models/trash.pt"))
    parser.add_argument("--arch", choices=ARCHS, default="large")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--own-photos", type=Path, help="score this folder; no training")
    args = parser.parse_args()
    if args.own_photos:
        score_own_photos(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
