from PIL import Image

from train import data
from train.real_world import SHOT_LIST, TACO_CLASSES, crop


def test_shot_list_has_five_different_items_per_class():
    assert set(SHOT_LIST) == set(TACO_CLASSES) == set(data.CLASSES)
    assert all(len(group) == 5 for group in SHOT_LIST.values())
    assert len({i for group in SHOT_LIST.values() for i in group}) == 30


def test_crop_is_square_and_contains_the_item():
    image = Image.new("RGB", (400, 300), "white")
    image.paste("red", (360, 10, 400, 110))  # touches the right edge
    result = crop(image, (360, 10, 40, 100))
    assert result.size == (130, 130)
    assert sum(p == (255, 0, 0) for p in result.getdata()) == 40 * 100
