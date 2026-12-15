import numpy as np

def train_test_split(x,y,test_size =0.2,random_state = None):
    n = len(x)
    
    rng = np.random.default_rng(random_state)
    
    indices = rng.permutation(n)
    
    n_test = int(test_size*n)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    x_train,x_test,y_train,y_test = x[train_indices],x[test_indices],y[train_indices],y[test_indices]
    return x_train,x_test,y_train,y_test