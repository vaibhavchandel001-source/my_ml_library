import numpy as np

X = np.array([1, 2, 3, 4, 5])
Y = np.array([2, 4, 6, 8, 10])

alpha  = 0.01
iteration = 1000
w = 0
b = 0
n = len(X)

for i in range(iteration):
    error = Y - w*X - b
    mse = error**2
    
    dw = -(2/n)*np.sum(error*X)
    
    db = -(2/n)*np.sum(error)
    
    w -= alpha*dw
    
    b -= alpha*db
    
    if i%100 == 0:
        print(f"M.S.E in {i}th iteration is = {mse}")

print(f"predicted ralation : y = {w}x + {b}")
x = np.array([6,7,8])
print(f"predicted y = {w*x + b}")