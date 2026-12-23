import numpy as np

from myml.preprocessing import PolynomialFeature, Standardisation
from myml.model_selection import train_test_split
from myml.linear_model import Ridge

np.random.seed(42)

# Generate noisy quadratic data
X = np.linspace(-3, 3, 100)
y = X**2 + np.random.normal(0, 2, 100)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Generate polynomial features
poly = PolynomialFeature(degree=5)

X_train_poly = poly.transform(X_train)
X_test_poly = poly.transform(X_test)

# Scale features
scaler = Standardisation()

X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

# Try different regularisation strengths
for lamda in [0, 0.001, 0.01, 0.1, 1, 10]:

    model = Ridge(
        alpha=0.01,
        lamda=lamda,
        iteration=20000
    )

    model.fit(X_train_scaled, y_train)

    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)

    print("\nAlpha:", lamda)
    print("Weights:", model.w)
    print("Weight magnitude:", np.linalg.norm(model.w))
    print("Training MSE:", model.mse(y_train, train_pred))
    print("Testing MSE:", model.mse(y_test, test_pred))