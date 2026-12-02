"""Snapshot export for the online dashboard."""
import numpy as np

from dashboard.export_share import pick_subset


def test_pick_subset_caps_each_split_and_spans_kF():
    split = np.repeat([0, 1, 2], [100, 10, 50])
    kF = np.random.default_rng(0).random(len(split))
    keep = pick_subset(split, kF, 20)
    counts = np.bincount(split[keep], minlength=3)
    assert list(counts) == [20, 10, 20]                 # small splits are kept whole
    m = split == 0
    assert kF[keep][split[keep] == 0].min() == kF[m].min()   # covers the full k_F range
    assert kF[keep][split[keep] == 0].max() == kF[m].max()
