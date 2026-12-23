import time
import numpy as np

from myml.decomposition import PCA
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=5000,
    n_features=50,
    n_informative=30,
    n_redundant=10,
    random_state=42
)

# Our PCA
our_model = PCA(n_components=10)

start = time.perf_counter()
X_our = our_model.fit_transform(X)
our_time = time.perf_counter() - start

# Sklearn PCA
sk_model = SklearnPCA(n_components=10)

start = time.perf_counter()
X_sk = sk_model.fit_transform(X)
sk_time = time.perf_counter() - start

print("OUR MODEL")
print("Execution time:", our_time)
print("Output shape:", X_our.shape)
print(
    "Explained variance ratio:",
    np.sum(our_model.explained_variance_ratio)
)

print("\nSKLEARN MODEL")
print("Execution time:", sk_time)
print("Output shape:", X_sk.shape)
print(
    "Explained variance ratio:",
    np.sum(sk_model.explained_variance_ratio_)
)