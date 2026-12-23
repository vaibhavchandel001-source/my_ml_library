import numpy as np

class KMeans:
    def __init__(self,k,init = "kmeans++",max_iter =100,tol = 1e-4,random_state = None):
        self.k = k
        self.init = init
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.tol = tol
        self.labels_ = None
        self.inertia_ = None
    
    def random(self,x,rng):
        
        indices = rng.choice(len(x),size= self.k,replace=False)

        return x[indices]
    
    def kmeans_plus_plus(self, x, rng):
        first_index = rng.choice(len(x))

        centroids = [x[first_index]]
        selected_indices = [first_index]

        for _ in range(1, self.k):

            distances = np.sum(
                (
                    x[:, np.newaxis, :]
                    - np.array(centroids)[np.newaxis, :, :]
                ) ** 2,
                axis=2
            )

            min_distances = np.min(distances, axis=1)
            total = np.sum(min_distances)

            remaining = np.setdiff1d(
                np.arange(len(x)),
                selected_indices
            )

            if total == 0:
                next_index = rng.choice(remaining)

            else:
                probabilities = min_distances / total

                next_index = rng.choice(
                    len(x),
                    p=probabilities
                )

                if next_index in selected_indices:
                    next_index = rng.choice(remaining)

            centroids.append(x[next_index])
            selected_indices.append(next_index)

        return np.array(centroids)    
    
    def initialize_centroid(self,x):
        rng = np.random.default_rng(self.random_state)
        
        if self.init == "kmeans++":
            self.centroids = self.kmeans_plus_plus(x,rng)
        else:
            self.centroids = self.random(x,rng)    
        
        return self.centroids
    
    def assign_cluster(self,x):
        
        distances = np.sum((x[:,np.newaxis,:]- self.centroids[np.newaxis,:,:])**2,axis = 2)
        
        return np.argmin(distances,axis=1)
    
    def update_centroid(self,x,label):
        new_centroid = np.zeros((self.k,x.shape[1]))
        for clusters in range(self.k):
            cluster_points = x[label == clusters]
            if len(cluster_points) > 0:
                new_centroid[clusters] = np.mean(cluster_points,axis=0)
            else :
                new_centroid[clusters] = self.centroids[clusters]
        self.centroids = new_centroid
        
        return self.centroids
    
    def calculate_inertia(self,x,labels):
        inertia = 0
        for cluster in range(self.k):
            centroid_data = x[labels == cluster]
            inertia += np.sum(np.sum((self.centroids[cluster]- centroid_data)**2, axis= 1),axis =0)
        return inertia
    
    def fit(self, x):
        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if x.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")

        if x.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        if not np.issubdtype(x.dtype, np.number):
            raise ValueError("X must contain numeric values.")

        if not np.all(np.isfinite(x)):
            raise ValueError("X must contain finite values.")

        if isinstance(self.k, (bool, np.bool_)) or not isinstance(
            self.k, (int, np.integer)
        ):
            raise ValueError("k must be an integer.")

        if self.k < 1:
            raise ValueError("k must be at least 1.")

        if self.k > len(x):
            raise ValueError("k cannot exceed the number of samples.")

        if self.init not in ("random", "kmeans++"):
            raise ValueError("init must be 'random' or 'kmeans++'.")

        self.initialize_centroid(x)

        for i in range(self.max_iter):
            old_centroid = self.centroids.copy()

            label = self.assign_cluster(x)
            self.update_centroid(x, label)

            centroid_shift = np.max(
                np.linalg.norm(old_centroid - self.centroids, axis=1)
            )

            if centroid_shift < self.tol:
                break

        self.labels_ = self.assign_cluster(x)
        self.inertia_ = self.calculate_inertia(x, self.labels_)

        return self

    def predict(self, x):
        x = np.asarray(x)

        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")

        if x.ndim != 2:
            raise ValueError("x must be a 2D array.")

        if x.shape[1] != self.centroids.shape[1]:
            raise ValueError("Number of features does not match training data.")
        
        labels = self.assign_cluster(x)
        
        return labels
    