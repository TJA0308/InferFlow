# InferFlow

Classifies a photo of a piece of trash into one of six classes, served through a
request batcher. The model, API and load test are done; the batcher comes next.

## Model

**The API serves `models/real_world.pt`**, trained on TrashNet plus photos of
real waste. It scores 82.0% on the TrashNet test photos and about 59% on
real-world litter (see [Real-world photos](#real-world-photos)). To serve the
original TrashNet-only model instead, set `INFERFLOW_MODEL=trash` before starting
the API. Both are the same network, so they run at the same speed.

### The TrashNet-only model

`models/trash.pt` is MobileNetV3-Large pretrained on ImageNet, with only its last layer retrained on
[TrashNet](https://github.com/garythung/trashnet) (2,527 photos, MIT license).

**Test accuracy: 83.8%** (316 of 377 photos). Details are in
[`results/model/metrics.json`](results/model/metrics.json) and the
[confusion matrix](results/model/confusion_matrix.csv).

| Class | Test photos | Recall | Precision |
|---|---|---|---|
| cardboard | 60 | 92% | 93% |
| glass | 75 | 76% | 84% |
| metal | 61 | 84% | 76% |
| paper | 89 | 92% | 85% |
| plastic | 72 | 81% | 84% |
| trash | 20 | 65% | 76% |

**How the split works.** TrashNet has several photos of many objects and doesn't
say which. If two photos of one bottle land in train and test, the score is
inflated. Photos that look alike (cosine similarity of at least 0.82 between
pretrained features) are grouped, and a group never spans two splits. This
catches most repeats, not all: two very different angles of one object can still
be separated. [`split.csv`](results/model/split.csv) lists every photo.

It matters: over 8 seeds, a plain random split scores 90.1% on average and the
grouped split 85.1% ([numbers](results/model/split_comparison.json), from
`python -m train.compare_splits`). Much of that gap is likely repeat photos. Some
may be that large look-alike groups mostly go to training, which leaves harder
photos in the test set.

**Limits.** TrashNet photos have plain backgrounds, so expect lower accuracy on
everyday photos. There is no compost class. The classes are materials, not bins:
foil and cans are both "metal", and plastics aren't split by number, though many
recycling programs treat them differently.

## Real-world photos

TrashNet items lie on plain backgrounds, so the models were also tested on public
photos of real litter from [TACO](https://github.com/pedropro/TACO), cropped to
one labelled item each. None of these photos were taken for this project.

| Last layer trained on | 30-item shot list | 657 other items | TrashNet test |
|---|---|---|---|
| TrashNet (`trash.pt`) | 17 of 30 | 49.6% | 83.8% |
| + RealWaste | 17 of 30 | 47.6% | 80.4% |
| + RealWaste + other TACO photos (`real_world.pt`, served) | 20 of 30 | 58.8% | 82.0% |

- **Accuracy drops a lot outside TrashNet**, from 83.8% to about half.
- **More photos from a different setting didn't help.**
  [RealWaste](https://github.com/sam-single/realwaste) shows landfill items on
  concrete. The change on the 657 items was between -5.7 and +1.9 points
  (95% interval).
- **Photos from the same kind of setting did**, by 5.2 to 13.0 points. Each item
  was scored by a model that saw no photo from its upload batch. The
  gain is uneven: recall on paper fell from 49% to 36%, and on glass from 59% to
  53%.
- 30 items are too few to tell 17 from 20 apart. The 657 items are the better
  evidence, though their labels weren't checked by hand.

`python -m train.real_world` repeats this (about 3 GB of downloads), and
[`results.json`](results/real_world/results.json) has every number. The photos
aren't in this repo. RealWaste's own page says CC BY-NC-SA 4.0 while its
[UCI page](https://archive.ics.uci.edu/dataset/908/realwaste) says CC BY 4.0, so
check the terms before any commercial use.

## API

`POST /predict` takes a JPEG, PNG or WebP photo of up to 10 MB in a form field
named `file`:

    curl -F file=@tests/fixtures/cardboard.jpg http://127.0.0.1:8000/predict
    {"label":"cardboard","confidence":0.548}

On Windows PowerShell, type `curl.exe` instead of `curl`. Unreadable files get a
400 error and oversized ones a 413.

## Load test

    python -m bench.load --name baseline --note "plugged in, Balanced power mode"

This starts the server itself, warms it up, then measures 1, 8 and 32 clients
sending requests back to back, three times each. It compares model calls that
overlap (`concurrent`) with one model call at a time (`serial`), using a fixed
number of CPU threads per call (`--torch-threads 1 4` compares several). Results and the machine's
specs go to `results/bench/<name>.json`. The load test and the server share one
machine, so the numbers are lower than a separate client would see.

## Run it

    python -m venv .venv            # then activate it
    pip install -r requirements.txt
    python -m pytest
    python -m uvicorn app.main:app  # starts the API; /docs has a try-it page
    python -m train.train           # optional: downloads the data, trains, scores the test set

To score your own photos, sort them into `own_photos/<class>/` as .jpg or .png
(the folder is ignored by git), then run:

    python -m train.train --own-photos own_photos --weights models/real_world.pt
