import time
import numpy as np

from myml.linear_model import LinearRegression
from sklearn.linear_model import LinearRegression as SklearnLR
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

X, y = make_regression(
    n_samples=5000,
    n_features=10,
    noise=10,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Our model
our_model = LinearRegression(
    learning_rate=0.01,
    iteration=5000
)

start = time.perf_counter()
our_model.fit(X_train, y_train)
our_fit_time = time.perf_counter() - start

start = time.perf_counter()
our_predictions = our_model.predict(X_test)
our_predict_time = time.perf_counter() - start

# Sklearn model
sk_model = SklearnLR()

start = time.perf_counter()
sk_model.fit(X_train, y_train)
sk_fit_time = time.perf_counter() - start

start = time.perf_counter()
sk_predictions = sk_model.predict(X_test)
sk_predict_time = time.perf_counter() - start

print("OUR MODEL")
print("Fit time:", our_fit_time)
print("Prediction time:", our_predict_time)
print("MSE:", mean_squared_error(y_test, our_predictions))

print("\nSKLEARN MODEL")
print("Fit time:", sk_fit_time)
print("Prediction time:", sk_predict_time)
print("MSE:", mean_squared_error(y_test, sk_predictions))