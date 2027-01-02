"""Test the model on real-world public photos, then train with some and compare.

    python -m train.real_world        needs about 3 GB of disk the first time

TACO (litter photographed where it lay) supplies the test items, cropped to one
labelled item each. RealWaste (items at a landfill) and the rest of TACO supply
extra training photos. Three versions of the last layer are compared:

    trashnet            the model in models/trash.pt
    + realwaste         retrained on TrashNet and RealWaste
    + realwaste + taco  retrained on those and on other TACO photos

Two tests:
    shot list   30 items picked by eye before any model saw them
    wide        every other usable TACO item. For the last version, TACO is split
                into five parts by upload batch, and each part is scored by a
                model that saw none of its batches.
"""

import json
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.model import ARCHS, Classifier
from train import data
from train.train import GROUP_THRESHOLD, backbone_features, confusion_matrix, train_head

TACO_JSON = (
    "https://raw.githubusercontent.com/pedropro/TACO/"
    "70479ad9adc3da971a8ae75ac97eb1026910eec7/data/annotations.json"
)
TACO_HOST = "https://img.tacodataset.org/"
REALWASTE = "sam-single/realwaste/156e8e9154eeb163df30fcfd767f55b19633bb06/RealWaste"
REALWASTE_COUNTS = {
    "Cardboard": 461, "Glass": 420, "Metal": 790,
    "Paper": 500, "Plastic": 921, "Miscellaneous Trash": 495,
}
OUT = Path("results/real_world")
WEIGHTS = Path("models/real_world.pt")
WEIGHT_DECAYS = [0.1, 1.0]
FOLDS = 5

# TACO's names mapped to our classes. Chip bags, wrappers, tissues and dirty cups
# count as trash, as in TrashNet. Names that fit no single class are left out.
TACO_CLASSES = {
    "plastic": ["Clear plastic bottle", "Other plastic bottle", "Spread tub", "Tupperware",
                "Other plastic container", "Disposable food container",
                "Disposable plastic cup", "Squeezable tube"],
    "glass": ["Glass bottle", "Glass jar", "Glass cup", "Broken glass"],
    "metal": ["Drink can", "Food Can", "Aluminium foil", "Metal lid", "Aerosol",
              "Metal bottle cap", "Scrap metal"],
    "paper": ["Normal paper", "Magazine paper", "Wrapping paper", "Paper bag"],
    "cardboard": ["Corrugated carton", "Other carton", "Pizza box", "Meal carton",
                  "Egg carton", "Toilet tube"],
    "trash": ["Crisp packet", "Other plastic wrapper", "Tissues", "Paper cup", "Foam cup",
              "Foam food container"],
}
# TACO annotation ids. TACO has no clear soda bottle, envelope or toothbrush, so
# those three are replaced by a white bottle, a paper bag and a foam cup.
SHOT_LIST = {
    "plastic": {2514: "water bottle", 3464: "white bottle", 46: "lotion bottle",
                3390: "food tub", 2198: "milk jug"},
    "glass": {2604: "honey jar", 2520: "sauce jar", 3431: "clear bottle",
              2513: "green bottle", 2986: "brown bottle"},
    "metal": {4477: "drink can", 4712: "crushed can", 2518: "food tin", 3267: "foil",
              128: "lid"},
    "paper": {3672: "newspaper", 508: "magazine page", 4463: "printed sheet",
              3395: "paper bag", 2821: "crumpled paper"},
    "cardboard": {3565: "shipping box", 276: "flattened box", 4594: "torn box",
                  2708: "cracker box", 3414: "pizza box"},
    "trash": {3091: "chip bag", 2363: "candy wrapper", 3682: "tissue", 197: "foam cup",
              4051: "dirty cup"},
}


def fetch(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        partial.write_bytes(response.read())
    partial.replace(path)


def fetch_all(jobs: list[tuple[str, Path]]) -> None:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))


def load_realwaste(folder: Path):
    names = {c.lower(): c for c in REALWASTE_COUNTS if c != "Miscellaneous Trash"}
    names["trash"] = "Miscellaneous Trash"
    items = [
        (f"{names[c]}/{names[c]}_{i}.jpg", c)
        for c in data.CLASSES
        for i in range(1, REALWASTE_COUNTS[names[c]] + 1)
    ]
    base = "https://raw.githubusercontent.com/" + REALWASTE
    fetch_all([(f"{base}/{urllib.parse.quote(f)}", folder / f) for f, _ in items])
    return [folder / f for f, _ in items], [c for _, c in items]


def crop(image: Image.Image, box) -> Image.Image:
    """A square around the item with some margin, kept inside the photo."""
    x, y, w, h = box
    side = min(max(w, h) * 1.3, *image.size)
    left = min(max(x + w / 2 - side / 2, 0), image.width - side)
    top = min(max(y + h / 2 - side / 2, 0), image.height - side)
    return image.crop(tuple(round(v) for v in (left, top, left + side, top + side)))


def load_taco(folder: Path) -> list[dict]:
    """Shot-list items first, then the wide set: one item per class per photo."""
    fetch(TACO_JSON, folder / "annotations.json")
    taco = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in taco["categories"]}
    images = {i["id"]: i for i in taco["images"]}
    to_class = {name: c for c, group in TACO_CLASSES.items() for name in group}
    usable = {}
    for a in taco["annotations"]:
        image, name = images[a["image_id"]], names[a["category_id"]]
        width, height = a["bbox"][2:]
        large_enough = max(width, height) >= 224 and min(width, height) >= 60
        if name in to_class and large_enough and image["flickr_url"].startswith(TACO_HOST):
            usable[a["id"]] = {
                "id": a["id"], "image": image["id"], "url": image["flickr_url"],
                "batch": image["file_name"].split("/")[0], "box": a["bbox"],
                "label": to_class[name], "path": folder / "crops" / f"{a['id']}.jpg",
            }

    chosen = [usable.pop(i) for group in SHOT_LIST.values() for i in group]
    held_out = {item["image"] for item in chosen}
    seen = set()
    for item in sorted(usable.values(), key=lambda item: -min(item["box"][2:])):
        key = (item["image"], item["label"])
        if item["image"] not in held_out and key not in seen:
            seen.add(key)
            chosen.append(item)

    photo = lambda item: folder / "photos" / f"{item['image']}.jpg"
    fetch_all(list({photo(i): (i["url"], photo(i)) for i in chosen}.values()))
    (folder / "crops").mkdir(exist_ok=True)
    for item in chosen:
        if not item["path"].exists():
            with Image.open(photo(item)) as image:
                small = crop(image.convert("RGB"), item["box"])
            small.thumbnail((512, 512))
            small.save(item["path"], quality=92)
    return chosen


class Photos:
    """Features of a set of photos, with their labels."""

    def __init__(self, model, transform, paths, labels):
        self.paths = paths
        self.pooled, x = backbone_features(model, transform, paths)
        _, flipped = backbone_features(model, transform, paths, flip=True)
        self.x, self.flipped = x.clone(), flipped.clone()
        self.y = torch.tensor([data.CLASSES.index(c) for c in labels])


def fit(parts: list[tuple[Photos, np.ndarray, np.ndarray]]):
    """Train the last layer on (photos, train indices, validation indices) parts."""
    x = torch.cat([t for p, tr, _ in parts for t in (p.x[tr], p.flipped[tr])])
    y = torch.cat([t for p, tr, _ in parts for t in (p.y[tr], p.y[tr])])
    x_val = torch.cat([p.x[va] for p, _, va in parts])
    y_val = torch.cat([p.y[va] for p, _, va in parts])
    tried = [train_head(x, y, x_val, y_val, wd, seed=0) for wd in WEIGHT_DECAYS]
    return min(tried, key=lambda t: t[1])[0]


def predict(head, photos: Photos, idx) -> np.ndarray:
    with torch.inference_mode():
        return head(photos.x[idx]).argmax(1).numpy()


def taco_part(taco: Photos, image: np.ndarray, idx: np.ndarray):
    """Hold back a sixth of the photos for validation, keeping each photo whole."""
    photos = np.unique(image[idx])
    np.random.default_rng(0).shuffle(photos)
    held = np.isin(image[idx], photos[: len(photos) // 6])
    return taco, idx[~held], idx[held]


class Setup:
    """The photos, their splits and the two tests, shared with train/fine_tune.py."""

    trashnet: Photos
    realwaste: Photos
    taco: Photos
    trashnet_split: list[np.ndarray]  # train, validation and test indices
    realwaste_split: list[np.ndarray]
    items: list[dict]
    image: np.ndarray  # which photo each TACO item was cropped from
    shots: np.ndarray
    wide: np.ndarray
    lookalike: np.ndarray  # wide items too similar to a shot-list item to train on
    fold: np.ndarray  # which fifth each wide item is scored in


def prepare(root: Path = Path("data")) -> Setup:
    s = Setup()
    trashnet_dir = data.download(root)
    files, trashnet_labels = zip(*data.list_images(trashnet_dir))
    print("Downloading RealWaste and TACO if needed...")
    realwaste_paths, realwaste_labels = load_realwaste(root / "realwaste")
    s.items = items = load_taco(root / "taco")

    print("Computing features...")
    build, weights = ARCHS["large"]
    model, transform = build(weights=weights), weights.transforms()
    s.trashnet = Photos(model, transform, [trashnet_dir / f for f in files], trashnet_labels)
    s.realwaste = Photos(model, transform, realwaste_paths, realwaste_labels)
    s.taco = Photos(model, transform, [i["path"] for i in items], [i["label"] for i in items])

    def split(photos, labels):
        groups = data.group_similar(photos.pooled.numpy(), list(labels), GROUP_THRESHOLD)
        splits = np.array(data.split_by_group(list(labels), groups))
        return [np.flatnonzero(splits == s) for s in data.SPLITS]

    s.trashnet_split = split(s.trashnet, trashnet_labels)
    s.realwaste_split = split(s.realwaste, realwaste_labels)

    n_shots = sum(len(group) for group in SHOT_LIST.values())
    s.shots, s.wide = np.arange(n_shots), np.arange(n_shots, len(items))
    s.image = np.array([i["image"] for i in items])
    batch = np.array([i["batch"] for i in items])

    # Photos that look like a shot-list item must not be trained on.
    unit = torch.nn.functional.normalize(s.taco.pooled, dim=1).numpy()
    s.lookalike = (unit[s.wide] @ unit[s.shots].T).max(axis=1) >= GROUP_THRESHOLD

    fold_of: dict[str, int] = {}
    sizes = [0] * FOLDS
    for name, count in Counter(batch[s.wide]).most_common():
        fold_of[name] = int(np.argmin(sizes))
        sizes[fold_of[name]] += count
    s.fold = np.array([fold_of[b] for b in batch[s.wide]])
    return s


def main() -> None:
    s = prepare()
    trashnet, realwaste, taco, items = s.trashnet, s.realwaste, s.taco, s.items
    image, shots, wide, fold = s.image, s.shots, s.wide, s.fold
    tn_train, tn_val, tn_test = s.trashnet_split
    rw_train, rw_val, rw_test = s.realwaste_split
    both = [(trashnet, tn_train, tn_val), (realwaste, rw_train, rw_val)]

    heads = {
        "trashnet": Classifier(Path("models/trash.pt")).network.classifier[-1],
        "+ realwaste": fit(both),
        "+ realwaste + taco": fit([*both, taco_part(taco, image, wide[~s.lookalike])]),
    }
    wide_predictions = {n: predict(h, taco, wide) for n, h in heads.items()}
    for k in range(FOLDS):
        head = fit([*both, taco_part(taco, image, wide[fold != k])])
        wide_predictions["+ realwaste + taco"][fold == k] = predict(head, taco, wide[fold == k])

    truth = taco.y.numpy()
    results: dict = {
        "shot_list_items": len(shots),
        "wide_items": len(wide),
        "lookalikes_left_out_of_training": int(s.lookalike.sum()),
        "models": {},
    }
    before = wide_predictions["trashnet"] == truth[wide]
    members = [np.flatnonzero(image[wide] == i) for i in np.unique(image[wide])]
    rng = np.random.default_rng(0)
    resamples = [
        np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        for _ in range(2000)
    ]
    for name, head in heads.items():
        right = wide_predictions[name] == truth[wide]
        change = [right[r].mean() - before[r].mean() for r in resamples]
        results["models"][name] = {
            "shot_list_correct": int((predict(head, taco, shots) == truth[shots]).sum()),
            "wide_accuracy": round(float(right.mean()), 4),
            "wide_change_95_percent_interval": [
                round(float(v), 4) for v in np.percentile(change, [2.5, 97.5])
            ],
            "wide_recall": {
                c: round(float(right[truth[wide] == i].mean()), 4)
                for i, c in enumerate(data.CLASSES)
            },
            "trashnet_test_accuracy": round(
                float((predict(head, trashnet, tn_test) == trashnet.y.numpy()[tn_test]).mean()), 4
            ),
            "realwaste_test_accuracy": round(
                float((predict(head, realwaste, rw_test) == realwaste.y.numpy()[rw_test]).mean()), 4
            ),
            "wide_confusion_matrix": confusion_matrix(
                truth[wide], wide_predictions[name]
            ).tolist(),
        }
    descriptions = [d for group in SHOT_LIST.values() for d in group.values()]
    answers = {n: predict(h, taco, shots) for n, h in heads.items()}
    results["shot_list"] = [
        {
            "taco_id": items[i]["id"], "item": descriptions[i], "label": items[i]["label"],
            **{n: data.CLASSES[a[i]] for n, a in answers.items()},
        }
        for i in shots
    ]
    # Saved for serving: the last version, as scored on the shot list.
    model = ARCHS["large"][0](weights=ARCHS["large"][1])
    model.classifier[-1] = heads["+ realwaste + taco"]
    torch.save(
        {"arch": "large", "classes": data.CLASSES, "state_dict": model.state_dict()}, WEIGHTS
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    for name, r in results["models"].items():
        print(f"{name:<20} shot list {r['shot_list_correct']}/{len(shots)}, wide "
              f"{r['wide_accuracy']:.1%}, TrashNet test {r['trashnet_test_accuracy']:.1%}, "
              f"RealWaste test {r['realwaste_test_accuracy']:.1%}")
    print(f"\nSaved {WEIGHTS} and {OUT}/results.json")


if __name__ == "__main__":
    main()
