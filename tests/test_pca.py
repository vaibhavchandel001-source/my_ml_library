import numpy as np
import pytest

from myml.decomposition import PCA


def test_pca_output_shape():

    X = np.random.default_rng(42).normal(size=(100, 5))

    model = PCA(n_components=3)

    X_reduced = model.fit_transform(X)

    assert X_reduced.shape == (100, 3)

def test_explained_variance_ratio():

    X = np.random.default_rng(42).normal(size=(100, 5))

    model = PCA(n_components=5)
    model.fit(X)

    assert np.all(model.explained_variance_ratio >= 0)
    assert np.all(model.explained_variance_ratio <= 1)

    assert np.isclose(
        np.sum(model.explained_variance_ratio),
        1.0
    )

def test_components_are_orthogonal():

    X = np.random.default_rng(42).normal(size=(100, 5))

    model = PCA(n_components=3)
    model.fit(X)

    result = model.components @ model.components.T

    assert np.allclose(result, np.eye(3))

def test_invalid_n_components():

    X = np.random.default_rng(42).normal(size=(100, 5))

    model = PCA(n_components=6)

    with pytest.raises(ValueError):
        model.fit(X)

def test_constant_features():
    X = np.array([
        [5, 2],
        [5, 2],
        [5, 2],
        [5, 2]
    ])

    model = PCA(n_components=2)
    model.fit(X)

    assert np.all(np.isfinite(model.explained_variance_ratio))
    assert np.allclose(model.explained_variance_ratio, [0, 0])

import pytest


def test_invalid_dimensions():
    X = np.array([1, 2, 3, 4])

    with pytest.raises(ValueError):
        PCA().fit(X)


def test_single_sample():
    X = np.array([[1, 2, 3]])

    with pytest.raises(ValueError):
        PCA().fit(X)


def test_zero_components():
    X = np.random.default_rng(42).normal(size=(100, 5))

    with pytest.raises(ValueError):
        PCA(n_components=0).fit(X)


def test_non_integer_components():
    X = np.random.default_rng(42).normal(size=(100, 5))

    with pytest.raises(ValueError):
        PCA(n_components=2.5).fit(X)


def test_nan_input():
    X = np.array([
        [1, 2],
        [3, np.nan],
        [5, 6]
    ])

    with pytest.raises(ValueError):
        PCA().fit(X)

def test_transform_before_fit():
    X = np.random.default_rng(42).normal(size=(10, 5))

    model = PCA(n_components=2)

    with pytest.raises(ValueError):
        model.transform(X)


def test_transform_wrong_feature_count():
    X_train = np.random.default_rng(42).normal(size=(100, 5))
    X_test = np.random.default_rng(42).normal(size=(20, 4))

    model = PCA(n_components=2)
    model.fit(X_train)

    with pytest.raises(ValueError):
        model.transform(X_test)


def test_transform_output_shape():
    X_train = np.random.default_rng(42).normal(size=(100, 5))
    X_test = np.random.default_rng(42).normal(size=(20, 5))

    model = PCA(n_components=2)
    model.fit(X_train)

    X_reduced = model.transform(X_test)

    assert X_reduced.shape == (20, 2)