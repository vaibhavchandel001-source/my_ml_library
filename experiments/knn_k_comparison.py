import numpy as np
from myml.neighbors import KNN
from myml.preprocessing import Standardisation
from myml.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

x,y = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant = 0,
    n_clusters_per_class= 1,
    random_state=42
)
train_x, test_x, train_y, test_y = train_test_split(x,y,random_state=42)

scaler = Standardisation()
scaled_train_x = scaler.fit_transform(train_x)
scaled_test_x = scaler.transform(test_x)

for i in (1,3,5,7,10,15,25,50):
    model = KNN(i)
    model.fit(scaled_train_x,train_y)
    prediction = model.predict(scaled_test_x)
    accuracy = accuracy_score(test_y, prediction)
    print(prediction)
    print(f"K = {i:2d} | Accuracy = {accuracy:.4f}")
