import numpy as np

from myml.cluster import KMeans
from sklearn.cluster import KMeans as skmeans
from sklearn.datasets import make_blobs

x,y = make_blobs(n_samples=400,
                 n_features=2,
                 centers= 4,
                 random_state=42)

my_model = KMeans(4,random_state=42)
my_model.fit(x)

sk_model = skmeans(4,init="random",
    max_iter=100,
    random_state=42,
    n_init=1,
    tol=1e-4)
sk_model.fit(x)

print("OUR MODEL")
print("Centroids:\n", my_model.centroids)
print("Inertia:", my_model.inertia_)

print("\nSKLEARN MODEL")
print("Centroids:\n", sk_model.cluster_centers_)
print("Inertia:", sk_model.inertia_)
