"""Download TrashNet, group photos of the same object, and split by group.

TrashNet has several photos of many objects, and its filenames don't say which.
If two photos of one bottle land in train and test, the test score is inflated.
So photos that look alike are grouped first, and a group never spans two splits.
"""

import csv
import hashlib
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Pinned to one commit and checked by hash, so everyone gets the same photos.
URL = (
    "https://raw.githubusercontent.com/garythung/trashnet/"
    "6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/dataset-resized.zip"
)
SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"


def download(data_dir: Path) -> Path:
    """Return the folder holding one subfolder per class, downloading if needed."""
    root = data_dir / "dataset-resized"
    if all((root / c).is_dir() for c in CLASSES):
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "dataset-resized.zip"
    if not archive.exists():
        print("Downloading TrashNet (43 MB)...")
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{archive} has an unexpected hash; delete it and retry")
    with zipfile.ZipFile(archive) as z:
        wanted = [n for n in z.namelist() if n.startswith("dataset-resized/")]
        z.extractall(data_dir, members=wanted)
    return root


def list_images(root: Path) -> list[tuple[str, str]]:
    """Return (path relative to root, class) for every photo, in a fixed order."""
    return [
        (f"{c}/{p.name}", c) for c in CLASSES for p in sorted((root / c).glob("*.jpg"))
    ]


def group_similar(features: np.ndarray, labels: list[str], threshold: float) -> list[int]:
    """Give each photo a group id.

    Two photos of the same class are linked when the cosine similarity of their
    features is at least `threshold`. Links chain: if A~B and B~C, all three share
    a group. That can merge different objects, which is the safe direction: it
    never leaks, it only makes the split a little coarser.
    """
    parent = list(range(len(labels)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    labels_arr = np.array(labels)
    for c in sorted(set(labels)):
        idx = np.flatnonzero(labels_arr == c)
        similar = np.triu(unit[idx] @ unit[idx].T >= threshold, k=1)
        for a, b in zip(*np.nonzero(similar)):
            parent[find(int(idx[b]))] = find(int(idx[a]))

    ids: dict[int, int] = {}
    return [ids.setdefault(find(i), len(ids)) for i in range(len(labels))]


def split_by_group(labels: list[str], groups: list[int], seed: int = 0) -> list[str]:
    """Assign whole groups to train, val or test, class by class.

    Groups are shuffled, then placed largest first into whichever split is
    furthest below its target share, so each class keeps roughly 70/15/15.
    """
    rng = random.Random(seed)
    members: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (label, group) in enumerate(zip(labels, groups)):
        members[label][group].append(i)

    result = [""] * len(labels)
    for label in sorted(members):
        class_groups = [members[label][g] for g in sorted(members[label])]
        rng.shuffle(class_groups)
        class_groups.sort(key=len, reverse=True)  # stable: ties stay shuffled
        total = sum(map(len, class_groups))
        counts = dict.fromkeys(SPLITS, 0)
        for group in class_groups:
            split = max(SPLITS, key=lambda s: SPLITS[s] - counts[s] / total)
            counts[split] += len(group)
            for i in group:
                result[i] = split
    return result


def write_split(path: Path, files, labels, groups, splits) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "group", "split"])
        w.writerows(zip(files, labels, groups, splits))
