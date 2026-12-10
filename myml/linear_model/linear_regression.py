import numpy as np

class LinearRegression :
    def __init__(self,learning_rate, iteration, w =0,b =0):
        self.learning_rate = learning_rate
        self.iteration = iteration
        self.w = w
        self.b = b
    
    def fit(self,x,y):
        n = len(x)
        
        for i in range(self.iteration):
            error = y - self.w*x - self.b
        
            dw = -(2/n)*np.sum(error*x)
            
            db = -(2/n)*np.sum(error)
            
            self.w -= self.learning_rate*dw
            
            self.b -= self.learning_rate*db
            
        return self
    
    def predict(self,x):
        return self.w*x +self.b
    
    def mse(self,y_true,y_pred):
        return np.mean((y_pred-y_true)**2)