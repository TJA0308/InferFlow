# InferFlow

Classifies a photo of a piece of trash into one of six classes, served through a
request batcher, and measures whether batching helps. On a laptop CPU, mostly it
doesn't: see [Does batching help?](#does-batching-help)

## Model

**The API serves `models/fine_tuned.pt`**, trained on TrashNet and photos of real
waste, with augmentation and class balancing. It scores 84.1% on the TrashNet
test photos and about 60% on real-world litter. Compared with the model before
it, the gain on litter is within the margin of error, and paper and glass got
worse there (see [Three more ideas](#three-more-ideas-same-network-size)).

Two earlier models can be served instead by setting `INFERFLOW_MODEL` before
starting the API. All three are the same network, so they run at the same speed.

| `INFERFLOW_MODEL` | Training | TrashNet test | Litter |
|---|---|---|---|
| `fine_tuned` (default) | TrashNet, real waste, augmentation, balancing | 84.1% | 59.8% |
| `real_world` | TrashNet and real waste, last layer only | 82.0% | 58.8% |
| `trash` | TrashNet only, last layer only | 83.8% | 49.6% |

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
| + RealWaste + other TACO photos (`real_world.pt`) | 20 of 30 | 58.8% | 82.0% |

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

### Three more ideas, same network size

Each row adds one idea to the row above. The winner was picked on validation
photos only.

| Version | Validation | 30-item list | 657 other items | TrashNet test |
|---|---|---|---|---|
| Last layer only (`real_world.pt`) | 71.9% | 20 of 30 | 58.8% | 82.0% |
| + training the last four blocks | 71.9% | 20 of 30 | 59.7% | 82.0% |
| + stronger augmentation | 74.4% | 20 of 30 | 61.3% | 83.5% |
| + class balancing (`fine_tuned.pt`, picked and served) | 74.8% | 23 of 30 | 59.8% | 84.1% |

- **Small gains at best.** Picking a version within each fifth of the 657 items
  scores 60.1% there. The change from `real_world.pt` was between -1.7 and +4.4
  points (95% interval), so it may be zero.
- **Training more blocks did nothing alone.** In four of six runs the best epoch
  was the starting point. Other learning rates weren't tried.
- **Augmentation raised the validation score in all six runs.** Balancing added
  little: it raised the score in four runs and lowered it in two.
- **Paper and glass stayed weak on litter.** With all three ideas, recall on paper
  went from 36% to 30% and on glass from 53% to 47%, while trash rose from 40% to
  51%.

`python -m train.fine_tune` repeats this (about 1.5 hours on 4 cores), and
[`accuracy_round.json`](results/real_world/accuracy_round.json) has every number.

### Data and terms

`python -m train.real_world` repeats this (about 3 GB of downloads), and
[`results.json`](results/real_world/results.json) has every number. The photos
aren't in this repo. RealWaste's own page says CC BY-NC-SA 4.0 while its
[UCI page](https://archive.ics.uci.edu/dataset/908/realwaste) says CC BY 4.0, so
check the terms before any commercial use.

## API

`POST /predict` takes a JPEG, PNG or WebP photo of up to 10 MB in a form field
named `file`:

    curl -F file=@tests/fixtures/cardboard.jpg http://127.0.0.1:8000/predict
    {"label":"cardboard","confidence":0.9998}

On Windows PowerShell, type `curl.exe` instead of `curl`. Unreadable files get a
400 error and oversized ones a 413.

## Does batching help?

Requests per second and P95 latency on a laptop (Intel i7-13650HX, 14 cores,
Windows 11, CPU only), with 1 CPU thread per model call. Median of three repeats,
with no errors.

| Clients | Overlapping calls | One call at a time | Batching |
|---|---|---|---|
| 1 | 38.6/s, 28 ms | 38.3/s, 29 ms | 21.5/s, 58 ms |
| 8 | **106.2/s, 94 ms** | 53.5/s, 156 ms | 54.9/s, 162 ms |
| 32 | 65.3/s, 1,835 ms | 52.6/s, 686 ms | 66.0/s, 613 ms |

- **The best result came without batching:** overlapping calls with 8 clients.
  Batching managed about half of that.
- **Batching helped with 32 clients.** It matched overlapping calls on throughput
  and had a third of their P95, though its typical (P50) request was slower, at
  461 ms against 149 ms. Against one call at a time it handled 26% more.
- **Batching hurt with 1 client.** There is nobody to share a batch with, and
  each request took about 21 ms longer. The batcher waits 5 ms by design; the
  rest isn't explained yet.
- **Likely reason, not tested separately:** batching pays off when a batch costs
  much less than its photos one by one. With 8 clients it was no faster than one
  call at a time, so a batch seems to save little here. Overlapping calls use
  several cores instead.
- **4 threads per call were slower** in every test with 8 or 32 clients.

Settings: batches of up to 8, a 5 ms wait and a queue of 64; no others were
tried. The laptop was in balanced power mode with a few apps open. Every run is in
[`comparison.json`](results/bench/comparison.json).

## Load test

    python -m bench.load --name comparison --modes concurrent serial batching --torch-threads 1 4

This starts the server itself, warms it up, then measures 1, 8 and 32 clients
sending requests back to back, three times each. It compares model calls that
overlap (`concurrent`), one model call at a time (`serial`) and batching, with a
fixed number of CPU threads per call. Results and the machine's specs go to `results/bench/<name>.json`. The load test and the server share one
machine, so the numbers are lower than a separate client would see.

## Run it

    python -m venv .venv            # then activate it
    pip install -r requirements.txt
    python -m pytest
    python -m uvicorn app.main:app  # starts the API; /docs has a try-it page
    python -m train.train           # optional: downloads the data, trains, scores the test set

To score your own photos, sort them into `own_photos/<class>/` as .jpg or .png
(the folder is ignored by git), then run:

    python -m train.train --own-photos own_photos --weights models/fine_tuned.pt
