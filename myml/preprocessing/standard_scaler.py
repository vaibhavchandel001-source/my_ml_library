import numpy as np

class Standardisation:
    def __init__(self):
        self.mean = None
        self.std = None
    
    def fit(self,x,axis = 0):
        self.mean = np.mean(x,axis)
        self.std = np.std(x,axis)
        return self
    
    def transform(self,x):
        return (x-self.mean)/self.std
    
    def fit_transform(self,x):
        self.fit(x)
        return self.transform(x)