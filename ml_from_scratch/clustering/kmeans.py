"""
k-Means Clustering Implementation from Scratch

Mathematical Background:
------------------------
k-Means partitions n observations into k clusters where each observation
belongs to the cluster with the nearest mean (centroid).

Algorithm Steps:
1. Initialize k centroids randomly
2. Assign each point to nearest centroid
3. Update centroids as mean of assigned points
4. Repeat steps 2-3 until convergence

Distance Metric:
    Euclidean distance: d(p,q) = sqrt(Σ(p_i - q_i)²)

Convergence:
    Algorithm stops when centroids don't change significantly
"""

import numpy as np


def euclidean_distance(point1, point2):
    """
    Calculate Euclidean distance between two points.
    
    Parameters:
    -----------
    point1 : array-like
        First point
    point2 : array-like
        Second point
        
    Returns:
    --------
    distance : float
        Euclidean distance
    """
    return np.sqrt(np.sum((np.array(point1) - np.array(point2)) ** 2))


class KMeans:
    """
    k-Means clustering algorithm.
    
    Parameters:
    -----------
    n_clusters : int, default=3
        Number of clusters
    max_iters : int, default=100
        Maximum number of iterations
    tol : float, default=1e-4
        Tolerance for convergence (change in centroids)
    random_state : int, default=None
        Random seed for reproducibility
        
    Attributes:
    -----------
    centroids : array of shape (n_clusters, n_features)
        Coordinates of cluster centers
    labels_ : array of shape (n_samples,)
        Labels of each point
    inertia_ : float
        Sum of squared distances to nearest cluster center
        
    Examples:
    ---------
    >>> X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8], [1, 0.6], [9, 11]])
    >>> kmeans = KMeans(n_clusters=2)
    >>> kmeans.fit(X)
    >>> print(kmeans.labels_)
    >>> print(kmeans.centroids)
    """
    
    def __init__(self, n_clusters=3, max_iters=100, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        
    def _initialize_centroids(self, X):
        """
        Initialize centroids randomly from data points.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        centroids : array, shape (n_clusters, n_features)
            Initial centroids
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # If k > n_samples, use replacement
        replace = self.n_clusters > len(X)
        
        # Randomly select k data points as initial centroids
        indices = np.random.choice(len(X), min(self.n_clusters, len(X)), replace=replace)
        
        centroids = X[indices].copy()
        
        # If we need more centroids than samples, duplicate some randomly
        if self.n_clusters > len(X):
            extra_needed = self.n_clusters - len(X)
            extra_indices = np.random.choice(len(X), extra_needed, replace=True)
            extra_centroids = X[extra_indices].copy()
            centroids = np.vstack([centroids, extra_centroids])
        
        return centroids
    
    def _assign_clusters(self, X, centroids):
        """
        Assign each data point to nearest centroid.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Data points
        centroids : array, shape (n_clusters, n_features)
            Current centroids
            
        Returns:
        --------
        labels : array, shape (n_samples,)
            Cluster assignment for each point
        """
        labels = []
        
        for point in X:
            # Calculate distance to each centroid
            distances = [euclidean_distance(point, centroid) for centroid in centroids]
            # Assign to nearest centroid
            label = np.argmin(distances)
            labels.append(label)
        
        return np.array(labels)
    
    def _update_centroids(self, X, labels):
        """
        Update centroids as mean of assigned points.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Data points
        labels : array, shape (n_samples,)
            Current cluster assignments
            
        Returns:
        --------
        centroids : array, shape (n_clusters, n_features)
            Updated centroids
        """
        centroids = np.zeros((self.n_clusters, X.shape[1]))
        
        for k in range(self.n_clusters):
            # Get all points assigned to cluster k
            cluster_points = X[labels == k]
            
            if len(cluster_points) > 0:
                # Update centroid as mean of assigned points
                centroids[k] = np.mean(cluster_points, axis=0)
            else:
                # If no points assigned, keep old centroid or reinitialize
                centroids[k] = self.centroids[k] if self.centroids is not None else X[np.random.randint(len(X))]
        
        return centroids
    
    def _compute_inertia(self, X, labels, centroids):
        """
        Compute sum of squared distances to nearest cluster center.
        
        Parameters:
        -----------
        X : array-like
            Data points
        labels : array
            Cluster assignments
        centroids : array
            Cluster centers
            
        Returns:
        --------
        inertia : float
            Sum of squared distances
        """
        inertia = 0.0
        for i, point in enumerate(X):
            centroid = centroids[labels[i]]
            inertia += euclidean_distance(point, centroid) ** 2
        return inertia
    
    def fit(self, X):
        """
        Fit k-Means clustering.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        X = np.array(X)
        
        # Initialize centroids
        self.centroids = self._initialize_centroids(X)
        
        # Iterate until convergence or max iterations
        for iteration in range(self.max_iters):
            # Store old centroids to check convergence
            old_centroids = self.centroids.copy()
            
            # Assign points to nearest centroid
            self.labels_ = self._assign_clusters(X, self.centroids)
            
            # Update centroids
            self.centroids = self._update_centroids(X, self.labels_)
            
            # Check for convergence
            centroid_shift = np.max([euclidean_distance(old_centroids[i], self.centroids[i]) 
                                    for i in range(self.n_clusters)])
            
            if centroid_shift < self.tol:
                break
        
        # Compute final inertia
        self.inertia_ = self._compute_inertia(X, self.labels_, self.centroids)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for samples.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        labels : array, shape (n_samples,)
            Cluster labels
        """
        if self.centroids is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        return self._assign_clusters(X, self.centroids)
    
    def fit_predict(self, X):
        """
        Fit k-Means and return cluster labels.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        labels : array, shape (n_samples,)
            Cluster labels
        """
        self.fit(X)
        return self.labels_
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing model parameters
        """
        return {
            'n_clusters': self.n_clusters,
            'centroids': self.centroids,
            'inertia': self.inertia_,
            'max_iters': self.max_iters
        }