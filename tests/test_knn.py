import numpy as np
import pytest

from myml.neighbors import KNN


def test_knn_predictions():

    X_train = np.array([
        [1, 1],
        [2, 2],
        [8, 8],
        [9, 9]
    ])

    y_train = np.array([0, 0, 1, 1])

    X_test = np.array([
        [1.5, 1.5],
        [8.5, 8.5]
    ])

    model = KNN(k=3)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert np.array_equal(predictions, [0, 1])
    
def test_prediction_shape():

    X_train = np.array([
        [1, 1],
        [2, 2],
        [8, 8],
        [9, 9]
    ])

    y_train = np.array([0, 0, 1, 1])

    X_test = np.array([
        [1.5, 1.5],
        [8.5, 8.5],
        [2.5, 2.5]
    ])

    model = KNN(k=3)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert predictions.shape == (3,)

def test_invalid_k():

    with pytest.raises(ValueError):
        KNN(k=0)