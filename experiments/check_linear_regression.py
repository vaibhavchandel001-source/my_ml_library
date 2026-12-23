import numpy as np
from myml.linear_model import LinearRegression

x = np.array([2,3,4,5])
y = np.array([8,11,14,17])
model = LinearRegression(0.01,1000) 
model.fit(x,y)
print(model.predict(7))