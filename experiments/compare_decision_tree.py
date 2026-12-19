import numpy as np
from myml.tree import DecisionTree
from myml.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification

x,y = make_classification(n_samples= 500,
                          n_features=2,
                          n_informative=2,
                          n_redundant=0,
                          n_clusters_per_class= 1,
                          random_state=42)

train_x, test_x, train_y, test_y =train_test_split(x,y,random_state=42)

my_tree = DecisionTree()
my_tree.fit(train_x,train_y)
our_predictions = my_tree.predict(test_x)

sk_tree = DecisionTreeClassifier(max_depth=5,
    min_samples_split=2,
    random_state=42)
sk_tree.fit(train_x,train_y)
sk_predictions = sk_tree.predict(test_x)

print("OUR MODEL")
print("Accuracy:", accuracy_score(test_y, our_predictions))

print("\nSCIKIT-LEARN MODEL")
print("Accuracy:", accuracy_score(test_y, sk_predictions))