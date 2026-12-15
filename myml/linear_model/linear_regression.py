import numpy as np

class LinearRegression :
    def __init__(self,learning_rate, iteration):
        self.learning_rate = learning_rate
        self.iteration = iteration
        self.w = None
        self.b = 0
    
    def fit(self,x,y):
        
        n , n_feature = x.shape
        self.w = np.zeros(n_feature)
        
        for i in range(self.iteration):
            error = x@self.w + self.b - y
        
            dw = (2/n)*(x.T@error)
            
            db = (2/n)*np.sum(error)
            
            self.w -= self.learning_rate*dw
            
            self.b -= self.learning_rate*db
            
        return self

    def predict(self,x):
        return x@self.w + self.b

    def mse(self,y_true,y_pred):
        return np.mean((y_pred-y_true)**2)