"""
k-Nearest Neighbors (k-NN) Implementation from Scratch

Mathematical Background:
------------------------
k-NN is a non-parametric classification algorithm that classifies 
new data points based on the k closest training examples.

Distance Metric (Euclidean):
    d(p, q) = sqrt(Σ(p_i - q_i)²)

Classification Rule:
    Assign the most common class among the k nearest neighbors
"""

import numpy as np
from collections import Counter
import math


def euclidean_distance(p1, p2):
    """
    Calculate Euclidean distance between two points.
    
    Formula: d = sqrt(Σ(p_i - q_i)²)
    
    Parameters:
    -----------
    p1 : array-like
        First point
    p2 : array-like
        Second point
        
    Returns:
    --------
    distance : float
        Euclidean distance between the points
    """
    squares = [(p - q) ** 2 for p, q in zip(p1, p2)]
    return math.sqrt(sum(squares))


class KNearestNeighbors:
    """
    k-Nearest Neighbors classifier.
    
    This implementation uses Euclidean distance to find the k nearest
    neighbors and performs majority voting for classification.
    
    Parameters:
    -----------
    k : int, default=3
        Number of neighbors to consider
    distance_metric : callable, default=euclidean_distance
        Function to compute distance between points
        
    Attributes:
    -----------
    X_train : array of shape (n_samples, n_features)
        Training data
    y_train : array of shape (n_samples,)
        Training labels
        
    Examples:
    ---------
    >>> X = np.array([[1, 2], [2, 3], [3, 4], [6, 7], [7, 8], [8, 9]])
    >>> y = np.array([0, 0, 0, 1, 1, 1])
    >>> knn = KNearestNeighbors(k=3)
    >>> knn.fit(X, y)
    >>> predictions = knn.predict([[5, 6]])
    """
    
    def __init__(self, k=3, distance_metric=None):
        self.k = k
        self.distance_metric = distance_metric or euclidean_distance
        self.X_train = None
        self.y_train = None
        
    def fit(self, X, y):
        """
        Fit the k-NN model (store training data).
        
        k-NN is a lazy learner - it doesn't actually "train" a model,
        it just stores the training data for later use.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target labels
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self
    
    def _predict_single(self, x):
        """
        Predict class for a single sample.
        
        Steps:
        1. Compute distances to all training points
        2. Find k nearest neighbors
        3. Return majority vote
        
        Parameters:
        -----------
        x : array-like, shape (n_features,)
            Single sample
            
        Returns:
        --------
        prediction : int
            Predicted class label
        """
        # Compute distances to all training points
        distances = [self.distance_metric(x, x_train) for x_train in self.X_train]
        
        # Get indices of k nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        
        # Get labels of k nearest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        
        # Return majority vote
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]
    
    def predict(self, X):
        """
        Predict class labels for samples.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted class labels
        """
        if self.X_train is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        
        # Handle single sample
        if X.ndim == 1:
            return self._predict_single(X)
        
        # Handle multiple samples
        predictions = [self._predict_single(x) for x in X]
        return np.array(predictions)
    
    def score(self, X, y):
        """
        Calculate accuracy score.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True labels
            
        Returns:
        --------
        accuracy : float
            Accuracy score
        """
        y = np.array(y)
        predictions = self.predict(X)
        return (predictions == y).mean()
    
    def predict_proba(self, X):
        """
        Predict class probabilities for samples.
        
        Returns the fraction of k neighbors for each class.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        probabilities : array, shape (n_samples, n_classes)
            Class probabilities
        """
        if self.X_train is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Get unique classes
        classes = np.unique(self.y_train)
        n_classes = len(classes)
        
        probabilities = []
        
        for x in X:
            # Compute distances to all training points
            distances = [self.distance_metric(x, x_train) for x_train in self.X_train]
            
            # Get indices of k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            
            # Get labels of k nearest neighbors
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            
            # Count votes for each class
            class_votes = Counter(k_nearest_labels)
            
            # Convert to probabilities
            probs = [class_votes.get(c, 0) / self.k for c in classes]
            probabilities.append(probs)
        
        return np.array(probabilities)
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing k and training data info
        """
        return {
            'k': self.k,
            'n_samples': len(self.X_train) if self.X_train is not None else 0,
            'n_features': self.X_train.shape[1] if self.X_train is not None else 0
        }


# Alias for more common naming convention
KNN = KNearestNeighbors