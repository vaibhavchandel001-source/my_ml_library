import numpy as np
from myml.model_selection import KFold


def test_each_sample_validated_once():
    X = np.arange(20).reshape(10, 2)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    validation_indices = []

    for train_idx, val_idx in kf.split(X):
        validation_indices.extend(val_idx)

        # No overlap between training and validation
        assert len(set(train_idx) & set(val_idx)) == 0

    # Every sample appears in validation exactly once
    assert sorted(validation_indices) == list(range(10))


def test_fold_sizes():
    X = np.arange(20).reshape(10, 2)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, val_idx in kf.split(X):
        assert len(train_idx) == 8
        assert len(val_idx) == 2


def test_reproducibility():
    X = np.arange(20).reshape(10, 2)

    kf1 = KFold(n_splits=5, shuffle=True, random_state=42)
    kf2 = KFold(n_splits=5, shuffle=True, random_state=42)

    splits1 = list(kf1.split(X))
    splits2 = list(kf2.split(X))

    for (train1, val1), (train2, val2) in zip(splits1, splits2):
        assert np.array_equal(train1, train2)
        assert np.array_equal(val1, val2)

import pytest


def test_invalid_n_splits():
    X = np.arange(20).reshape(10, 2)

    with pytest.raises(ValueError):
        KFold(n_splits=1).split(X).__next__()


def test_n_splits_greater_than_samples():
    X = np.arange(4).reshape(2, 2)

    with pytest.raises(ValueError):
        KFold(n_splits=3).split(X).__next__()


def test_non_integer_n_splits():
    X = np.arange(20).reshape(10, 2)

    with pytest.raises(ValueError):
        KFold(n_splits=2.5).split(X).__next__()