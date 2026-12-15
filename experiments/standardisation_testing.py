import numpy as np
from myml.preprocessing import Standardisation

x = np.array([[2, 80],
    [4, 90],
    [6, 75],
    [8, 95],
    [10, 85]])

stand_x = Standardisation()
stand_x.fit(x)

print(stand_x.mean,stand_x.std)

print(stand_x.transform(x))

new_x =stand_x.fit_transform(x)

print(np.mean(new_x,axis =0),np.std(new_x,axis =0))