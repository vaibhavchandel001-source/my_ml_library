import numpy as np
from myml.preprocessing import Standardisation
from myml.linear_model import LinearRegression

x = np.array([[2, 80],
    [4, 90],
    [6, 75],
    [8, 95],
    [10, 85]])

y = np.array([50, 70, 65, 90, 85])

scaler = Standardisation()
scaled_x = scaler.fit_transform(x)

model1 = LinearRegression(0.0000001,10000)
model1.fit(x,y)
print(model1.w,model1.b)

model2 = LinearRegression(0.01,10000)
model2.fit(scaled_x,y)
print(model2.w,model2.b)
print(f"scaled model mse: {model2.mse(y,model2.predict(scaled_x))}")

from sklearn.linear_model import LinearRegression as SklearnLR

sk_model = SklearnLR()
sk_model.fit(x, y)

print("\nSKLEARN REFERENCE")
print("Weights:", sk_model.coef_)
print("Bias:", sk_model.intercept_)
print("MSE:", np.mean((sk_model.predict(x) - y)**2))