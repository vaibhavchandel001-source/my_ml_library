import numpy as np
import matplotlib.pyplot as plt

from myml.cluster import KMeans
from sklearn.datasets import make_blobs

x,y = make_blobs(n_samples= 400,
                 n_features=2,
                 centers= 4,
                 random_state=42)
inertias = []
k_values = range(1,11)

for k in k_values:
    model = KMeans(k,max_iter=100,random_state=42)
    model.fit(x)
    
    inertias.append(model.inertia_)
    
plt.plot(k_values,inertias,marker = "o")
plt.xlabel("Number of clusters: k")
plt.ylabel("inertia")
plt.title("elbow method")
plt.xticks(list(k_values))
plt.show()