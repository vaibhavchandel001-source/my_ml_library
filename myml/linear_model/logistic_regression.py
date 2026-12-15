import numpy as np

def sigmoid(z):
        return 1/(1+np.exp(-z))

def binary_cross_entory(y,y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred,epsilon,1-epsilon)
    return -np.mean(
        y*np.log(y_pred) + (1-y)*np.log(1-y_pred)
    )

class LogisticRegression:
    def __init__(self,alpha,iteration):
        self.alpha = alpha
        self.iteration = iteration
        self.w = None
        self.b = None
        
    
    
    def fit(self,x,y):
        n,n_feature = np.shape(x)
        
        self.w = np.zeros(n_feature)
        self.b = 0
        
        for i in range(self.iteration):
            
            error = sigmoid(x@self.w + self.b) - y
            dw = (1/n)*(x.T@error)
            db = (1/n)*np.sum(error)
            
            self.w -= self.alpha*dw
            self.b -= self.alpha*db
        
        return self
    
    def predict_prob(self,x):
        return sigmoid(x@self.w + self.b)
    
    def predict(self,x):
        prob = self.predict_prob(x)
        return (prob >= 0.5).astype(int)
    
    def loss(self,y,y_pred):
        return binary_cross_entory(y,y_pred)