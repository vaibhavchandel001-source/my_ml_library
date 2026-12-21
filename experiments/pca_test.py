import numpy as np

from myml.decomposition import PCA
from sklearn.decomposition import PCA as skPCA
from sklearn.datasets import make_classification

x,y = make_classification(n_samples= 400,
                          n_features= 5,
                          n_informative= 3,
                          n_redundant= 1,
                          random_state= 42)

my_model = PCA(3)
x_reduced = my_model.fit_transform(x)

sk_model = skPCA(n_components=3)
sk_x_reduced = sk_model.fit_transform(x)

print("OUR MODEL")
print("Components:")
print(my_model.components)
print("Explained variance:")
print(my_model.explained_variance)
print("Explained variance ratio:")
print(my_model.explained_variance_ratio)

print("\nSKLEARN MODEL")
print("Components:")
print(sk_model.components_)
print("Explained variance:")
print(sk_model.explained_variance_)
print("Explained variance ratio:")
print(sk_model.explained_variance_ratio_)

print("\nTRANSFORMED DATA COMPARISON")

print("Our first 5 rows:")
print(x_reduced[:5])

print("Sklearn first 5 rows:")
print(sk_x_reduced[:5])

