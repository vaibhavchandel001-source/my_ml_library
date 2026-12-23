import numpy as np


def train_test_split(x, y, test_size=0.2, random_state=None):

    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if len(x) != len(y):
        raise ValueError("X and y must have the same number of samples.")

    if len(x) < 2:
        raise ValueError("Dataset must contain at least 2 samples.")

    if not isinstance(test_size, (int, float, np.integer, np.floating)):
        raise ValueError("test_size must be numeric.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    n = len(x)

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n)

    n_test = int(test_size * n)

    if n_test == 0:
        raise ValueError("test_size produces an empty test set.")

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    x_train = x[train_indices]
    x_test = x[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return x_train, x_test, y_train, y_test