import numpy as np
from myml.tree import DecisionTree
import pytest

def test_decision_tree_predictions():

    X = np.array([
        [1],
        [2],
        [3],
        [8],
        [9],
        [10]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = DecisionTree(max_depth=3)
    model.fit(X, y)

    predictions = model.predict(X)

    assert np.array_equal(predictions, y)

def test_decision_tree_prediction_shape():

    X = np.array([
        [1],
        [2],
        [8],
        [9]
    ])

    y = np.array([0, 0, 1, 1])

    model = DecisionTree(max_depth=3)
    model.fit(X, y)

    X_test = np.array([
        [1.5],
        [8.5],
        [5]
    ])

    predictions = model.predict(X_test)

    assert predictions.shape == (3,)

def test_predict_before_fit():

    model = DecisionTree()

    X_test = np.array([[1], [2]])

    with pytest.raises(ValueError):
        model.predict(X_test)