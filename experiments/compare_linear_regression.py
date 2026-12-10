import numpy as np
from sklearn.linear_model import LinearRegression as skmodel
from myml.linear_model import LinearRegression as mymodel

x = np.array([1,2,3,4])
y = np.array([2,4,6,8])

sk_model = skmodel()
my_model = mymodel(0.01,1000)

sk_model.fit(x.reshape(-1,1),y)
my_model.fit(x,y)

print("Our model:")
print("Weight:", my_model.w)
print("Bias:", my_model.b)

print("\nScikit-learn:")
print("Weight:", sk_model.coef_[0])
print("Bias:", sk_model.intercept_)

new_X = np.array([6, 7, 8])

print("\nOur predictions:", my_model.predict(new_X))
print(
    "Sklearn predictions:",
    sk_model.predict(new_X.reshape(-1, 1))
)