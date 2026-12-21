import numpy as np

class PCA:
    def __init__(self,n_components = None):
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance = None
        self.explained_variance_ratio = None
    
    def fit(self,x):
        x = np.asarray(x)
        self.mean = np.mean(x,axis=0)
        
        x_c = x-self.mean
        
        n_sample = np.shape(x_c)[0]
        
        cov_mat = (x_c.T @x_c)/n_sample
        
        eigen_values ,eigen_vectors = np.linalg.eigh(cov_mat)
        sorted_indices = np.argsort(eigen_values)[::-1]
        eigen_values = eigen_values[sorted_indices]
        eigen_vectors = eigen_vectors[:,sorted_indices]
        
        if self.n_components == None:
            self.n_components = np.shape(x)[1]
        
        self.components = eigen_vectors[:,:self.n_components].T
        
        self.explained_variance = eigen_values[:self.n_components]
        
        self.explained_variance_ratio = self.explained_variance/np.sum(eigen_values)
        
        return self
    
    def transform(self,x):
        x = np.asarray(x)
        x_c = x- self.mean
        
        return x_c@self.components.T
    
    def fit_transform(self,x):
        self.fit(x)
        return self.transform(x)