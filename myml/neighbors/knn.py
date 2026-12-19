import numpy as np

class KNN:
    def __init__(self,k):
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        self.k = k
        self.x_train = None
        self.y_train = None
    
    def fit(self,x,y):
        if x.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")

        if len(x) != len(y):
            raise ValueError("X and y must have the same number of samples")

        if len(x) < self.k:
            raise ValueError("k cannot be greater than number of training samples")
        self.x_train = x
        self.y_train = y
        return self
    
    def predict(self,x):
        if self.x_train is None:
            raise ValueError("Model has not been fitted yet")

        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("X must be a 2D array")

        if x.shape[1] != self.x_train.shape[1]:
            raise ValueError("Number of features does not match training data")
        prediction = []
        
        for xi in x :
            distances = np.sqrt( np.sum((self.x_train - xi)**2,axis=1))
            
            indices = np.argsort(distances)
            
            label = self.y_train[indices[:self.k]]
            
            votes = np.bincount(label)
            
            prediction.append(np.argmax(votes))
        
        return np.array(prediction)
        
