import numpy as np

class Ridge:
    def __init__(self,learning_rate = 0.1,alpha = 0.1,iteration = 1000):
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.iteration = iteration
        self.w = None
        self.b = None
    
    def fit(self,x,y):
        n, n_feature = x.shape
        self.w = np.zeros(n_feature)
        self.b = 0
        
        for i in range(self.iteration):
            error = x@self.w + self.b - y
            dw = (2/n)*(x.T@error) + 2* self.alpha*self.w
            db = (2/n)*np.sum(error)
            self.w -= self.learning_rate*dw
            self.b -= self.learning_rate*db
        
        return self
    
    def predict(self,x):
        return x@self.w +self.b
    
    def mse(self,y,y_pred):
        return np.mean((y- y_pred)**2)
                