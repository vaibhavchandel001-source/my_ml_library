import numpy as np
from myml.preprocessing import PolynomialFeature
from myml.preprocessing import Standardisation
from myml.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5])
y = np.array([1, 8, 27, 64, 125])

poly_trans = PolynomialFeature(3)
poly_x = poly_trans.transform(x)
print(poly_x)
scaler = Standardisation()
sc_poly_x =scaler.fit_transform(poly_x)

model = LinearRegression(0.01,10000)
model.fit(sc_poly_x,y)
print(model.w,model.b)
print(model.predict(scaler.transform(poly_trans.transform(np.array([7])))))