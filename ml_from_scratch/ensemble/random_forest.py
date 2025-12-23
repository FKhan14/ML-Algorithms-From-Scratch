"""
Random Forest Implementation from Scratch

Mathematical Background:
------------------------
Random Forest is an ensemble learning method that builds multiple
decision trees and combines their predictions through voting.

Key Features:
- Bootstrap sampling (sampling with replacement)
- Random feature selection at each split
- Majority voting for classification

Bagging:
    Each tree is trained on a bootstrap sample (random sample with replacement)
    
Feature Randomness:
    At each split, only a random subset of features is considered
"""

import numpy as np
from scipy import stats
from ml_from_scratch.classification.decision_tree import DecisionTreeClassifier


def bootstrap_sample(X, y):
    """
    Create a bootstrap sample from dataset.
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix
    y : array-like, shape (n_samples,)
        Target labels
        
    Returns:
    --------
    X_sample, y_sample : tuple of arrays
        Bootstrap sample
    """
    n_samples = X.shape[0]
    indices = np.random.choice(n_samples, n_samples, replace=True)
    return X[indices], y[indices]


class RandomForestClassifier:
    """
    Random Forest classifier using decision trees.
    
    Parameters:
    -----------
    n_estimators : int, default=100
        Number of trees in the forest
    max_depth : int, default=5
        Maximum depth of each tree
    min_samples_split : int, default=2
        Minimum samples required to split a node
    random_state : int, default=None
        Random seed for reproducibility
        
    Attributes:
    -----------
    trees : list
        List of trained decision trees
        
    Examples:
    ---------
    >>> X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    >>> y = np.array([0, 0, 1, 1])
    >>> rf = RandomForestClassifier(n_estimators=10, max_depth=3)
    >>> rf.fit(X, y)
    >>> predictions = rf.predict(X)
    """
    
    def __init__(self, n_estimators=100, max_depth=5, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
        
    def fit(self, X, y):
        """
        Build a forest of trees from training data.
        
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
        X = np.array(X)
        y = np.array(y)
        
        self.trees = []
        
        # Set random seed if provided
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Build each tree
        for i in range(self.n_estimators):
            # Create bootstrap sample
            X_sample, y_sample = bootstrap_sample(X, y)
            
            # Train decision tree
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            tree.fit(X_sample, y_sample)
            
            self.trees.append(tree)
        
        return self
    
    def predict(self, X):
        """
        Predict class labels using majority voting.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted class labels
        """
        if not self.trees:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        
        # Get predictions from all trees
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        
        # Majority vote
        predictions = stats.mode(tree_predictions, axis=0, keepdims=False)[0]
        
        return predictions
    
    def predict_proba(self, X):
        """
        Predict class probabilities as the mean predicted probability.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        probabilities : array, shape (n_samples, n_classes)
            Class probabilities
        """
        if not self.trees:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        
        # Get predictions from all trees
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        
        # Get unique classes
        classes = np.unique(tree_predictions)
        n_classes = len(classes)
        n_samples = X.shape[0]
        
        # Calculate probability as proportion of votes
        probabilities = np.zeros((n_samples, n_classes))
        
        for i in range(n_samples):
            for j, cls in enumerate(classes):
                probabilities[i, j] = np.sum(tree_predictions[:, i] == cls) / self.n_estimators
        
        return probabilities
    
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
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing model parameters
        """
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'n_trees': len(self.trees)
        }