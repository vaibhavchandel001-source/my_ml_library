import numpy as np

class Ridge:
    def __init__(self,alpha,lamda,iteration):
        self.alpha = alpha
        self.lamda = lamda
        self.iteration = iteration
        self.w = None
        self.b = None
    
    def fit(self,x,y):
        n, n_feature = x.shape
        self.w = np.zeros(n_feature)
        self.b = 0
        
        for i in range(self.iteration):
            error = x@self.w + self.b - y
            dw = (2/n)*(x.T@error) + 2* self.lamda*self.w
            db = (2/n)*np.sum(error)
            self.w -= self.alpha*dw
            self.b -= self.alpha*db
        
        return self
    
    def predict(self,x):
        return x@self.w +self.b
    
    def mse(self,y,y_pred):
        return np.mean((y- y_pred)**2)
                