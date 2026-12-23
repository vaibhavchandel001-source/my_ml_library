import numpy as np
from myml.linear_model import LogisticRegression


def test_probability_range():

    X = np.array([
        [1, 2],
        [2, 1],
        [3, 4],
        [4, 3],
        [5, 6],
        [6, 5]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        alpha=0.01,
        iteration=5000
    )

    model.fit(X, y)

    probabilities = model.predict_prob(X)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

def test_predictions_are_binary():

    X = np.array([
        [1, 2],
        [2, 1],
        [3, 4],
        [4, 3],
        [5, 6],
        [6, 5]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        alpha=0.01,
        iteration=5000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert set(np.unique(predictions)).issubset({0, 1})

def test_classification_accuracy():

    X = np.array([
        [1, 2],
        [2, 1],
        [3, 4],
        [4, 3],
        [5, 6],
        [6, 5]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        alpha=0.01,
        iteration=5000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    accuracy = np.mean(predictions == y)

    assert accuracy >= 0.95