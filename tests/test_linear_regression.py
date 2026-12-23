import numpy as np
import pytest
from myml.linear_model import LinearRegression


def test_linear_regression_prediction():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([3, 5, 7, 9])

    model = LinearRegression(
        learning_rate=0.01,
        iteration=5000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert np.allclose(predictions, y, atol=0.1)
    
def test_single_feature():

    X = np.array([[2], [4], [6]])
    y = np.array([5, 9, 13])

    model = LinearRegression(
        learning_rate=0.01,
        iteration=5000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (3,)
    
def test_invalid_input():

    X = np.array([1, 2, 3, 4])
    y = np.array([3, 5, 7, 9])

    model = LinearRegression(
        learning_rate=0.01,
        iteration=1000
    )

    with pytest.raises(ValueError):
        model.fit(X, y)