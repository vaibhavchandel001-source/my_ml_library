import numpy as np
from myml.tree import DecisionTree

X = np.array([
    [2, 10],
    [3, 20],
    [5, 15],
    [7, 30],
    [8, 25]
])

y = np.array([0, 0, 0, 1, 1])

tree = DecisionTree()
tree.fit(X,y)

test_x = np.array([
    [1, 12],
    [4, 18],
    [9, 22]
])

predictions = tree.predict(test_x)

print("Predictions:", predictions)
