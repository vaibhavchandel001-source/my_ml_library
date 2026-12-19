import numpy as np
from myml.neighbors import KNN
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X_train = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 7],
    [7, 8],
    [8, 8]
])

y_train = np.array([0, 0, 0, 1, 1, 1])

X_test = np.array([
    [2, 2],
    [7, 7],
    [4, 5]
])

y_test = np.array([0, 1, 1])

mymodel = KNN(3)
mymodel.fit(X_train,y_train)
print(mymodel.predict(X_test))

skmodel = KNeighborsClassifier(3)
skmodel.fit(X_train,y_train)
print(skmodel.predict(X_test))