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

        if x.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if x.shape[0] < 2:
            raise ValueError("X must contain at least 2 samples.")

        if x.shape[1] == 0:
            raise ValueError("X must contain at least 1 feature.")

        if not np.issubdtype(x.dtype, np.number) or not np.all(np.isfinite(x)):
            raise ValueError("X must contain finite numeric values.")
        
        self.mean = np.mean(x,axis=0)
        
        x_c = x-self.mean
        n_features = x.shape[1]

        if self.n_components is not None:
            if not isinstance(self.n_components, (int, np.integer)):
                raise ValueError("n_components must be an integer.")

        if not 1 <= self.n_components <= n_features:
            raise ValueError(
                "n_components must be between 1 and n_features."
            )
        n_sample = np.shape(x_c)[0]
        
        cov_mat = (x_c.T @x_c)/n_sample
        
        eigen_values ,eigen_vectors = np.linalg.eigh(cov_mat)
        sorted_indices = np.argsort(eigen_values)[::-1]
        eigen_values = eigen_values[sorted_indices]
        eigen_vectors = eigen_vectors[:,sorted_indices]
        
        n_components = self.n_components

        if n_components is None:
            n_components = n_features
        
        self.components = eigen_vectors[:,:n_components].T
        
        self.explained_variance = eigen_values[:n_components]
        
        total_variance = np.sum(eigen_values)

        if total_variance == 0:
            self.explained_variance_ratio = np.zeros(
                len(self.explained_variance)
            )
        else:
            self.explained_variance_ratio = (
                self.explained_variance / total_variance
            )
        return self
    
    def transform(self, x):

        if self.mean is None or self.components is None:
            raise ValueError("PCA has not been fitted yet.")

        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if x.shape[1] != len(self.mean):
            raise ValueError(
                "Number of features does not match training data."
            )

        if not np.issubdtype(x.dtype, np.number):
            raise ValueError("X must contain numeric values.")

        if not np.all(np.isfinite(x)):
            raise ValueError("X must contain finite values.")

        x_c = x - self.mean

        return x_c @ self.components.T
    
    def fit_transform(self,x):
        self.fit(x)
        return self.transform(x)
