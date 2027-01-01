"""Load the trained model, turn photos into tensors, and predict a batch."""

import io
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import models

ARCHS = {
    "small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
}
FORMATS = ["JPEG", "PNG", "WEBP"]
# A small file can unpack into an enormous picture and use up memory. 50 million
# pixels is above what most phones save.
MAX_PIXELS = 50_000_000


class BadImage(ValueError):
    """The bytes are not a photo we can read."""


def to_rgb(image: Image.Image) -> Image.Image:
    # Phones store rotation as metadata; apply it so photos aren't sideways.
    return ImageOps.exif_transpose(image).convert("RGB")


class Classifier:
    def __init__(self, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        build, weights = ARCHS[checkpoint["arch"]]
        self.classes: list[str] = checkpoint["classes"]
        self.transform = weights.transforms()
        self.network = build(num_classes=len(self.classes))
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()

    def preprocess(self, photo: bytes) -> torch.Tensor:
        """Turn an uploaded file into the tensor the network expects."""
        try:
            with Image.open(io.BytesIO(photo), formats=FORMATS) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise BadImage("The image has too many pixels.")
                return self.transform(to_rgb(image))
        except BadImage:
            raise
        except Exception as error:  # Pillow raises many types for broken files
            raise BadImage("The file is not a readable JPEG, PNG or WebP image.") from error

    @torch.inference_mode()
    def predict_batch(self, inputs: list[torch.Tensor]) -> list[tuple[str, float]]:
        """Return (class, confidence) for each input, in the same order."""
        probabilities = self.network(torch.stack(inputs)).softmax(dim=1)
        confidence, index = probabilities.max(dim=1)
        return [(self.classes[i], c) for i, c in zip(index.tolist(), confidence.tolist())]
