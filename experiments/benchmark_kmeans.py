import time
import numpy as np

from myml.cluster import KMeans
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_blobs

X, y = make_blobs(
    n_samples=5000,
    n_features=5,
    centers=5,
    random_state=42
)

# Our model
our_model = KMeans(
    k=5,
    init="kmeans++",
    max_iter=100,
    random_state=42
)

start = time.perf_counter()
our_model.fit(X)
our_fit_time = time.perf_counter() - start

# Sklearn model
sk_model = SklearnKMeans(
    n_clusters=5,
    init="k-means++",
    max_iter=100,
    n_init=1,
    random_state=42
)

start = time.perf_counter()
sk_model.fit(X)
sk_fit_time = time.perf_counter() - start

print("OUR MODEL")
print("Fit time:", our_fit_time)
print("Inertia:", our_model.inertia_)

print("\nSKLEARN MODEL")
print("Fit time:", sk_fit_time)
print("Inertia:", sk_model.inertia_)