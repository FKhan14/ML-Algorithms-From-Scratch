"""
Unit tests for clustering algorithms
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.clustering.kmeans import KMeans, euclidean_distance


class TestEuclideanDistance:
    """Test cases for Euclidean distance"""
    
    def test_distance_zero(self):
        """Test distance between identical points"""
        p1 = [1, 2, 3]
        p2 = [1, 2, 3]
        assert euclidean_distance(p1, p2) < 0.001
    
    def test_distance_simple(self):
        """Test simple distance calculation"""
        p1 = [0, 0]
        p2 = [3, 4]
        distance = euclidean_distance(p1, p2)
        assert abs(distance - 5.0) < 0.001


class TestKMeans:
    """Test cases for k-Means clustering"""
    
    def test_simple_clustering(self):
        """Test basic clustering with clear groups"""
        # Two clear clusters
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], 
                      [8, 8], [1, 0.6], [9, 11]])
        
        kmeans = KMeans(n_clusters=2, random_state=42)
        kmeans.fit(X)
        
        # Should create 2 clusters
        assert len(np.unique(kmeans.labels_)) == 2
        assert len(kmeans.labels_) == len(X)
        assert kmeans.centroids.shape == (2, 2)
    
    def test_three_clusters(self):
        """Test with 3 clusters"""
        # Three distinct groups
        X = np.array([[1, 1], [1, 2], [2, 1],
                      [5, 5], [5, 6], [6, 5],
                      [9, 9], [9, 10], [10, 9]])
        
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(X)
        
        # Should create 3 clusters
        assert len(np.unique(kmeans.labels_)) == 3
        assert kmeans.centroids.shape == (3, 2)
    
    def test_predict(self):
        """Test prediction on new data"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8]])
        
        kmeans = KMeans(n_clusters=2, random_state=42)
        kmeans.fit(X)
        
        # Predict on new points
        new_points = np.array([[1, 1], [9, 9]])
        labels = kmeans.predict(new_points)
        
        assert len(labels) == 2
        assert all(label in [0, 1] for label in labels)
    
    def test_fit_predict(self):
        """Test fit_predict method"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8]])
        
        kmeans = KMeans(n_clusters=2, random_state=42)
        labels = kmeans.fit_predict(X)
        
        assert len(labels) == len(X)
        assert len(np.unique(labels)) <= 2
    
    def test_inertia(self):
        """Test inertia calculation"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8]])
        
        kmeans = KMeans(n_clusters=2, random_state=42)
        kmeans.fit(X)
        
        # Inertia should be positive
        assert kmeans.inertia_ >= 0
    
    def test_convergence(self):
        """Test that algorithm converges"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], 
                      [8, 8], [1, 0.6], [9, 11]])
        
        kmeans = KMeans(n_clusters=2, max_iters=100, random_state=42)
        kmeans.fit(X)
        
        # Should have centroids and labels
        assert kmeans.centroids is not None
        assert kmeans.labels_ is not None
    
    def test_different_random_states(self):
        """Test with different random initializations"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8]])
        
        kmeans1 = KMeans(n_clusters=2, random_state=42)
        kmeans1.fit(X)
        
        kmeans2 = KMeans(n_clusters=2, random_state=123)
        kmeans2.fit(X)
        
        # Both should converge (may have different solutions)
        assert kmeans1.centroids is not None
        assert kmeans2.centroids is not None
    
    def test_single_cluster(self):
        """Test with k=1"""
        X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8]])
        
        kmeans = KMeans(n_clusters=1, random_state=42)
        kmeans.fit(X)
        
        # All points should be in cluster 0
        assert all(label == 0 for label in kmeans.labels_)
        assert kmeans.centroids.shape == (1, 2)
    
    def test_more_clusters_than_points(self):
        """Test with k > n_samples"""
        X = np.array([[1, 2], [3, 4]])
        
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(X)
        
        # Should still work (some clusters may be empty)
        assert kmeans.centroids.shape == (3, 2)
    
    def test_iris_dataset(self):
        """Test with iris dataset"""
        from sklearn.datasets import load_iris
        
        iris = load_iris()
        X = iris.data
        
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(X)
        
        # Should create 3 clusters
        assert len(np.unique(kmeans.labels_)) == 3
        assert kmeans.centroids.shape == (3, 4)
    
    def test_get_params(self):
        """Test parameter retrieval"""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        
        kmeans = KMeans(n_clusters=2, max_iters=50, random_state=42)
        kmeans.fit(X)
        
        params = kmeans.get_params()
        
        assert 'n_clusters' in params
        assert 'centroids' in params
        assert 'inertia' in params
        assert 'max_iters' in params
        assert params['n_clusters'] == 2
        assert params['max_iters'] == 50
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        kmeans = KMeans()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            kmeans.predict(X)
    
    def test_high_dimensional_data(self):
        """Test with higher dimensional data"""
        X = np.random.randn(50, 10)
        
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(X)
        
        assert kmeans.centroids.shape == (3, 10)
        assert len(kmeans.labels_) == 50


if __name__ == '__main__':
    pytest.main([__file__, '-v'])