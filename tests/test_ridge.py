import numpy as np
import pytest
from myml.linear_model import Ridge


def test_ridge_shrinks_weights():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6]
    ])

    y = np.array([5, 8, 11, 14, 17])

    model_low = Ridge(
        learning_rate=0.01,
        iteration=5000,
        alpha=0.1
    )

    model_high = Ridge(
        learning_rate=0.01,
        iteration=5000,
        alpha=10
    )

    model_low.fit(X, y)
    model_high.fit(X, y)

    norm_low = np.linalg.norm(model_low.w)
    norm_high = np.linalg.norm(model_high.w)

    assert norm_high < norm_low

def test_ridge_prediction():

    X = np.array([
        [1],
        [2],
        [3],
        [4]
    ])

    y = np.array([3, 5, 7, 9])

    model = Ridge(
        learning_rate=0.01,
        iteration=5000,
        alpha=0.1
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (4,)
    assert np.all(np.isfinite(predictions))

def test_ridge_invalid_input():

    X = np.array([1, 2, 3, 4])
    y = np.array([3, 5, 7, 9])

    model = Ridge()

    with pytest.raises(ValueError):
        model.fit(X, y)