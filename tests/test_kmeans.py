import numpy as np
from myml.cluster import KMeans


def test_centroid_shape():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 2],
        [8, 9],
        [9, 8],
        [10, 9]
    ])

    model = KMeans(k=2, random_state=42)

    model.fit(X)

    assert model.centroids.shape == (2, 2)

def test_cluster_labels():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 2],
        [8, 9],
        [9, 8],
        [10, 9]
    ])

    model = KMeans(k=2, random_state=42)

    model.fit(X)

    assert np.all(model.labels_ >= 0)
    assert np.all(model.labels_ < 2)

def test_inertia_non_negative():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 2],
        [8, 9],
        [9, 8],
        [10, 9]
    ])

    model = KMeans(k=2, random_state=42)

    model.fit(X)

    assert model.inertia_ >= 0
    assert np.isfinite(model.inertia_)

def test_kmeans_predict():

    X_train = np.array([
        [1, 2],
        [2, 3],
        [3, 2],
        [8, 9],
        [9, 8],
        [10, 9]
    ])

    X_test = np.array([
        [1.5, 2],
        [9, 9]
    ])

    model = KMeans(k=2, random_state=42)
    model.fit(X_train)

    predictions = model.predict(X_test)

    assert predictions.shape == (2,)
    assert np.all(predictions >= 0)
    assert np.all(predictions < 2)

def test_empty_cluster():
    X = np.array([
        [1, 1],
        [1, 1],
        [1, 1],
        [1, 1]
    ])

    model = KMeans(k=3, random_state=42)
    model.fit(X)

    assert np.all(np.isfinite(model.centroids))
    assert np.all(np.isfinite(model.inertia_))
import pytest


def test_invalid_k():
    X = np.array([[1, 2], [3, 4]])

    with pytest.raises(ValueError):
        KMeans(k=0).fit(X)


def test_k_greater_than_samples():
    X = np.array([[1, 2], [3, 4]])

    with pytest.raises(ValueError):
        KMeans(k=3).fit(X)


def test_invalid_init():
    X = np.array([[1, 2], [3, 4]])

    with pytest.raises(ValueError):
        KMeans(k=2, init="unknown").fit(X)


def test_invalid_dimensions():
    X = np.array([1, 2, 3, 4])

    with pytest.raises(ValueError):
        KMeans(k=2).fit(X)


def test_nan_input():
    X = np.array([
        [1, 2],
        [3, np.nan],
        [5, 6]
    ])

    with pytest.raises(ValueError):
        KMeans(k=2).fit(X)