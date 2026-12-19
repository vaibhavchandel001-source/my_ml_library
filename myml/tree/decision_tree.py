import numpy as np

def gini(y):
    classes , counts = np.unique(y,return_counts= True)
    probabilities = counts/len(y)
    
    return 1- np.sum(probabilities**2)
    

class Node:
    def __init__(self,feature = None, threshold = None, left = None, right = None, value = None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right 
        self.value= value

class DecisionTree:
    def __init__(self,max_depth = 5, min_samples_split = 2,min_samples_leaf = 1):
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")

        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        
    def gini(self,y):
        classes , counts = np.unique(y,return_counts= True)
        probabilities = counts/len(y)
        
        return 1- np.sum(probabilities**2)
    
    def weighted_gini(self,left_y,right_y):
        n = len(left_y) + len(right_y)
        return len(left_y)*self.gini(left_y)/n + len(right_y)*self.gini(right_y)/n
    
    def  best_split(self,x,y):
        n_samples, n_features = x.shape

        best_gini = float("inf")
        best_feature = None
        best_threshold = None

        for feature in range(n_features):

            feature_values = x[:, feature]
            unique_values = np.unique(feature_values)

            thresholds = (
                unique_values[:-1] + unique_values[1:]
            ) / 2

            for threshold in thresholds:
                
                left_split = feature_values <= threshold
                right_split = feature_values > threshold
                if (np.sum(left_split) < self.min_samples_leaf or 
                    np.sum(right_split) < self.min_samples_leaf):
                    continue
                
                current_gini = self.weighted_gini(y[left_split],y[right_split])
                
                if current_gini < best_gini:
                    best_gini = current_gini
                    best_feature = feature
                    best_threshold = threshold
    
        return best_gini,best_feature,best_threshold 
    
    def build_tree(self,x,y, depth =0):
        n_sample = len(y)
        
        if len(np.unique(y)) ==1:
            return Node(value= y[0])
        
        if n_sample < self.min_samples_split or depth >= self.max_depth:
            classes , counts = np.unique(y,return_counts= True)
            return Node(value= classes[np.argmax(counts)])
        
        gini , feature , threshold = self.best_split(x,y)
        
        if feature is None:
            classes, counts = np.unique(y, return_counts=True)
            return Node(value=classes[np.argmax(counts)])
        
        left_mask = x[:,feature] <= threshold
        right_mask = x[:,feature] > threshold
        
        left_child = self.build_tree(x[left_mask],y[left_mask],depth +1)
        right_child = self.build_tree(x[right_mask],y[right_mask],depth +1)
    
        return Node(feature= feature,
                threshold= threshold,left= left_child,right= right_child)
    
    
    def fit(self, x, y):

        x = np.asarray(x)
        y = np.asarray(y)
        
        if x.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")

        if len(x) != len(y):
            raise ValueError("X and y must have equal samples")

        if len(y) == 0:
            raise ValueError("Training data cannot be empty")

        if not np.issubdtype(x.dtype, np.number):
            raise ValueError("X must contain numerical values")

        if not np.all(np.isfinite(x)):
            raise ValueError("X cannot contain NaN or infinity")

        if not np.all(np.isfinite(y)) and np.issubdtype(y.dtype, np.number):
            raise ValueError("y cannot contain NaN or infinity")

        self.root = self.build_tree(x, y)

        return self
    
    def predict_one(self,x):
        
        node = self.root
        
        while node.value is None: 
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        
        return node.value
    
    def predict(self,x):
            
        if self.root is None:
            raise ValueError("Model has not been fitted")

        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("X must be a 2D array")
        
        predictions = []
        for i in x :
            predictions.append(self.predict_one(i))

        return np.array(predictions)
