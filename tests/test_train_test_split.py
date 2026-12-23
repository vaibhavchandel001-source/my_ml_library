import numpy as np
import pytest
from myml.model_selection import train_test_split


def test_split_sizes():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    assert len(X_train) == 40
    assert len(X_test) == 10
    assert len(y_train) == 40
    assert len(y_test) == 10


def test_no_overlap():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    assert len(set(y_train) & set(y_test)) == 0


def test_reproducibility():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)

    split1 = train_test_split(X, y, random_state=42)
    split2 = train_test_split(X, y, random_state=42)

    for a, b in zip(split1, split2):
        assert np.array_equal(a, b)

def test_invalid_test_size():
    X = np.arange(10).reshape(5, 2)
    y = np.arange(5)

    with pytest.raises(ValueError):
        train_test_split(X, y, test_size=1.5)


def test_mismatched_lengths():
    X = np.arange(10).reshape(5, 2)
    y = np.arange(4)

    with pytest.raises(ValueError):
        train_test_split(X, y)


def test_invalid_test_size_zero():
    X = np.arange(10).reshape(5, 2)
    y = np.arange(5)

    with pytest.raises(ValueError):
        train_test_split(X, y, test_size=0)