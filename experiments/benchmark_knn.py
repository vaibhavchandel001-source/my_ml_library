import time
import numpy as np

from myml.neighbors import KNN
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=5000,
    n_features=10,
    n_informative=8,
    n_redundant=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Our model
our_model = KNN(k=5)

start = time.perf_counter()
our_model.fit(X_train, y_train)
our_train_time = time.perf_counter() - start

start = time.perf_counter()
our_predictions = our_model.predict(X_test)
our_predict_time = time.perf_counter() - start

# Sklearn model
sk_model = KNeighborsClassifier(n_neighbors=5)

start = time.perf_counter()
sk_model.fit(X_train, y_train)
sk_train_time = time.perf_counter() - start

start = time.perf_counter()
sk_predictions = sk_model.predict(X_test)
sk_predict_time = time.perf_counter() - start

print("OUR MODEL")
print("Training time:", our_train_time)
print("Prediction time:", our_predict_time)
print("Accuracy:", np.mean(our_predictions == y_test))

print("\nSKLEARN MODEL")
print("Training time:", sk_train_time)
print("Prediction time:", sk_predict_time)
print("Accuracy:", np.mean(sk_predictions == y_test))