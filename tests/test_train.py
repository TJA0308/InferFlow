import numpy as np
import torch
from PIL import Image
from torchvision import models

from app.model import Classifier
from train import data
from train.train import backbone_features, confusion_matrix, summarize


def test_confusion_matrix_rows_are_true_classes():
    matrix = confusion_matrix([0, 0, 1], [0, 2, 1])
    assert matrix[0, 0] == 1 and matrix[0, 2] == 1 and matrix[1, 1] == 1
    summary = summarize(matrix)
    assert summary["accuracy"] == 0.6667
    assert summary["per_class"]["cardboard"]["recall"] == 0.5
    assert summary["per_class"]["trash"]["recall"] is None  # no trash photos


def test_saved_model_gives_the_same_answers(tmp_path):
    torch.manual_seed(0)
    model = models.mobilenet_v3_small(num_classes=len(data.CLASSES)).eval()
    torch.save(
        {"arch": "small", "classes": data.CLASSES, "state_dict": model.state_dict()},
        tmp_path / "m.pt",
    )
    noise = np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "photo.png")

    classifier = Classifier(tmp_path / "m.pt")
    loaded = classifier.network
    x = classifier.preprocess((tmp_path / "photo.png").read_bytes()).unsqueeze(0)
    with torch.inference_mode():
        assert torch.equal(loaded(x), model(x))
        # Training feeds the last layer cached features; serving runs the whole
        # network. Both must lead to the same output.
        _, features = backbone_features(loaded, classifier.transform, [tmp_path / "photo.png"])
        assert torch.allclose(loaded.classifier[-1](features), loaded(x), atol=1e-5)
