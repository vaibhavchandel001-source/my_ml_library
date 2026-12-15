import numpy as np

class PolynomialFeature:
    def __init__(self,degree =2):
        self.degree = degree
    
    def transform(self,x):
        
        poly_x = x.reshape(-1,1)
        
        for i in range(2,self.degree + 1):
            poly_x = np.column_stack((poly_x,x**i))
        return poly_x