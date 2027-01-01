from collections import Counter

import numpy as np

from train.data import group_similar, split_by_group


def test_similar_photos_share_a_group_and_links_chain():
    angles = np.radians([0, 10, 20, 90])
    features = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # Neighbours are 10 degrees apart; the first and third are 20 apart.
    groups = group_similar(features, ["glass"] * 4, threshold=np.cos(np.radians(11)))
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_different_classes_are_never_grouped():
    groups = group_similar(np.ones((2, 3)), ["glass", "metal"], threshold=0.9)
    assert groups[0] != groups[1]


def _example():
    labels, groups, g = [], [], 0
    for label, n_groups in [("glass", 80), ("trash", 40)]:
        for i in range(n_groups):
            size = 1 + i % 4
            labels += [label] * size
            groups += [g] * size
            g += 1
    return labels, groups


def test_no_group_spans_two_splits():
    labels, groups = _example()
    seen = {}
    for group, split in zip(groups, split_by_group(labels, groups)):
        assert seen.setdefault(group, split) == split


def test_each_class_keeps_roughly_the_target_shares():
    labels, groups = _example()
    splits = split_by_group(labels, groups)
    for label in set(labels):
        counts = Counter(s for s, l in zip(splits, labels) if l == label)
        total = sum(counts.values())
        assert abs(counts["train"] / total - 0.70) < 0.03
        assert abs(counts["val"] / total - 0.15) < 0.03
        assert abs(counts["test"] / total - 0.15) < 0.03


def test_split_is_repeatable():
    labels, groups = _example()
    assert split_by_group(labels, groups, seed=1) == split_by_group(labels, groups, seed=1)
    assert split_by_group(labels, groups, seed=1) != split_by_group(labels, groups, seed=2)
