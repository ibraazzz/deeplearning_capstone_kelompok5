import numpy as np
from pathlib import Path

def test_split_file_exists():
    assert Path("data/processed/split_indices.npz").exists()

def test_split_integrity():
    data = np.load("data/processed/split_indices.npz")

    train = set(data["idx_train"].tolist())
    val = set(data["idx_val"].tolist())
    test = set(data["idx_test"].tolist())

    assert len(train) == 32
    assert len(val) == 16
    assert len(test) == 16

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

    assert len(train | val | test) == 64
