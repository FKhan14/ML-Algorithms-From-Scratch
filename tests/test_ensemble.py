"""
Unit tests for ensemble algorithms
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.ensemble.random_forest import RandomForestClassifier, bootstrap_sample


class TestBootstrapSample:
    """Test cases for bootstrap sampling"""
    
    def test_bootstrap_size(self):
        """Test that bootstrap sample has same size as original"""
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 1, 0, 1])
        
        X_sample, y_sample = bootstrap_sample(X, y)
        
        assert len(X_sample) == len(X)
        assert len(y_sample) == len(y)
    
    def test_bootstrap_with_replacement(self):
        """Test that bootstrap samples with replacement"""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([0, 1, 2])
        
        # Run bootstrap multiple times
        samples_seen = set()
        for _ in range(10):
            X_sample, y_sample = bootstrap_sample(X, y)
            samples_seen.add(tuple(y_sample))
        
        # Should see different samples
        assert len(samples_seen) > 1


class TestRandomForestClassifier:
    """Test cases for Random Forest classifier"""
    
    def test_simple_classification(self):
        """Test basic classification"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5],
                      [5, 6], [6, 7], [7, 8], [8, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
        rf.fit(X, y)
        
        # Test predictions
        predictions = rf.predict(X)
        accuracy = (predictions == y).mean()
        
        # Should achieve good accuracy
        assert accuracy >= 0.75
    
    def test_n_estimators(self):
        """Test that correct number of trees are built"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        n_trees = 15
        rf = RandomForestClassifier(n_estimators=n_trees, random_state=42)
        rf.fit(X, y)
        
        assert len(rf.trees) == n_trees
    
    def test_multiclass_classification(self):
        """Test with more than 2 classes"""
        X = np.array([[1, 1], [1, 2], [2, 1],
                      [5, 5], [5, 6], [6, 5],
                      [9, 9], [9, 10], [10, 9]])
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        
        rf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)
        rf.fit(X, y)
        
        predictions = rf.predict(X)
        
        # Should handle 3 classes
        assert all(pred in [0, 1, 2] for pred in predictions)
    
    def test_predict_proba(self):
        """Test probability predictions"""
        X = np.array([[1, 2], [2, 3], [8, 9], [9, 10]])
        y = np.array([0, 0, 1, 1])
        
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        rf.fit(X, y)
        
        probs = rf.predict_proba(X)
        
        # Check probabilities
        assert probs.shape[0] == len(X)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        
        # Check probabilities sum to 1
        for i in range(len(X)):
            assert abs(probs[i].sum() - 1.0) < 0.001
    
    def test_score_accuracy(self):
        """Test accuracy scoring"""
        X = np.array([[1, 1], [1, 2], [2, 1], [2, 2],
                      [8, 8], [8, 9], [9, 8], [9, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        rf = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)
        rf.fit(X, y)
        
        accuracy = rf.score(X, y)
        
        # Should achieve high accuracy
        assert accuracy >= 0.75
    
    def test_iris_dataset(self):
        """Test with iris dataset"""
        from sklearn.datasets import load_iris
        from sklearn.model_selection import train_test_split
        
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.3, random_state=42
        )
        
        rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        rf.fit(X_train, y_train)
        
        accuracy = rf.score(X_test, y_test)
        
        # Should achieve good accuracy on iris
        assert accuracy > 0.85
    
    def test_single_tree(self):
        """Test with single tree (equivalent to decision tree)"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        rf = RandomForestClassifier(n_estimators=1, max_depth=3, random_state=42)
        rf.fit(X, y)
        
        predictions = rf.predict(X)
        
        # Should still work with 1 tree
        assert len(predictions) == len(y)
        assert len(rf.trees) == 1
    
    def test_different_max_depths(self):
        """Test with different max_depth values"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        # Shallow trees
        rf1 = RandomForestClassifier(n_estimators=10, max_depth=1, random_state=42)
        rf1.fit(X, y)
        
        # Deep trees
        rf2 = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=42)
        rf2.fit(X, y)
        
        # Both should work
        pred1 = rf1.predict(X)
        pred2 = rf2.predict(X)
        
        assert len(pred1) == len(y)
        assert len(pred2) == len(y)
    
    def test_random_state_reproducibility(self):
        """Test that random_state gives reproducible results"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        rf1 = RandomForestClassifier(n_estimators=10, random_state=42)
        rf1.fit(X, y)
        pred1 = rf1.predict(X)
        
        rf2 = RandomForestClassifier(n_estimators=10, random_state=42)
        rf2.fit(X, y)
        pred2 = rf2.predict(X)
        
        # Same random state should give same predictions
        np.testing.assert_array_equal(pred1, pred2)
    
    def test_get_params(self):
        """Test parameter retrieval"""
        X = np.array([[1, 2], [2, 3], [3, 4]])
        y = np.array([0, 0, 1])
        
        rf = RandomForestClassifier(n_estimators=25, max_depth=3, min_samples_split=5)
        rf.fit(X, y)
        
        params = rf.get_params()
        
        assert 'n_estimators' in params
        assert 'max_depth' in params
        assert 'min_samples_split' in params
        assert 'n_trees' in params
        assert params['n_estimators'] == 25
        assert params['max_depth'] == 3
        assert params['min_samples_split'] == 5
        assert params['n_trees'] == 25
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        rf = RandomForestClassifier()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            rf.predict(X)
    
    def test_predict_proba_before_fit_raises_error(self):
        """Test that predict_proba before fitting raises error"""
        rf = RandomForestClassifier()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            rf.predict_proba(X)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])