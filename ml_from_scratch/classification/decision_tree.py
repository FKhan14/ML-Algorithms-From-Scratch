"""
Decision Tree Classifier Implementation from Scratch

Mathematical Background:
------------------------
Decision trees recursively split data based on features to create
a tree structure for classification.

Gini Impurity:
    Gini = 1 - Σ(p_i²)
    where p_i is the proportion of class i in the node

Split Quality:
    The best split minimizes weighted Gini impurity of child nodes

Stopping Criteria:
    - Maximum depth reached
    - Minimum samples per node
    - Node purity (all samples same class)
"""

import numpy as np
from collections import Counter


def gini_index(groups, classes):
    """
    Calculate Gini index for a split.
    
    The Gini index measures the impurity of a split. Lower is better.
    
    Parameters:
    -----------
    groups : list of arrays
        List containing left and right groups after split
    classes : list
        List of unique class values
        
    Returns:
    --------
    gini : float
        Gini index for the split
    """
    # Count total instances
    n_instances = float(sum([len(group) for group in groups]))
    
    gini = 0.0
    
    # Calculate weighted Gini for each group
    for group in groups:
        size = float(len(group))
        
        # Avoid division by zero
        if size == 0:
            continue
        
        score = 0.0
        
        # Score the group based on class distribution
        for class_val in classes:
            p = [row[-1] for row in group].count(class_val) / size
            score += p * p
        
        # Weight the group score by its relative size
        gini += (1.0 - score) * (size / n_instances)
    
    return gini


def test_split(index, value, dataset):
    """
    Split a dataset based on an attribute and value.
    
    Parameters:
    -----------
    index : int
        Feature index to split on
    value : float
        Threshold value for split
    dataset : array
        Dataset to split
        
    Returns:
    --------
    left, right : tuple of lists
        Left and right splits
    """
    left, right = list(), list()
    
    for row in dataset:
        if row[index] < value:
            left.append(row)
        else:
            right.append(row)
    
    return left, right


def get_split(dataset):
    """
    Find the best split point for a dataset.
    
    Tests all possible splits and returns the one with lowest Gini index.
    
    Parameters:
    -----------
    dataset : array
        Dataset to find best split for
        
    Returns:
    --------
    split : dict
        Dictionary containing best split info (index, value, groups)
    """
    class_values = list(set(row[-1] for row in dataset))
    b_index, b_value, b_score, b_groups = 999, 999, 999, None
    
    # Try each feature
    for index in range(len(dataset[0]) - 1):
        # Try each value in that feature
        for row in dataset:
            groups = test_split(index, row[index], dataset)
            gini = gini_index(groups, class_values)
            
            # Check if this is better than current best
            if gini < b_score:
                b_index, b_value, b_score, b_groups = index, row[index], gini, groups
    
    return {'index': b_index, 'value': b_value, 'groups': b_groups}


def create_terminal(group):
    """
    Create a terminal node (leaf) with the most common class.
    
    Parameters:
    -----------
    group : list
        Group of samples
        
    Returns:
    --------
    class : int or str
        Most common class in the group
    """
    outcomes = [row[-1] for row in group]
    return max(set(outcomes), key=outcomes.count)


def split_node(node, max_depth, min_size, depth):
    """
    Create child splits for a node or make it terminal.
    
    Recursively builds the tree by splitting nodes.
    
    Parameters:
    -----------
    node : dict
        Current node to split
    max_depth : int
        Maximum tree depth
    min_size : int
        Minimum samples required to split
    depth : int
        Current depth in tree
    """
    left, right = node['groups']
    del(node['groups'])
    
    # Check for no split (all samples on one side)
    if not left or not right:
        node['left'] = node['right'] = create_terminal(left + right)
        return
    
    # Check for max depth
    if depth >= max_depth:
        node['left'], node['right'] = create_terminal(left), create_terminal(right)
        return
    
    # Process left child
    if len(left) <= min_size:
        node['left'] = create_terminal(left)
    else:
        node['left'] = get_split(left)
        split_node(node['left'], max_depth, min_size, depth + 1)
    
    # Process right child
    if len(right) <= min_size:
        node['right'] = create_terminal(right)
    else:
        node['right'] = get_split(right)
        split_node(node['right'], max_depth, min_size, depth + 1)


def build_tree(train, max_depth, min_size):
    """
    Build a decision tree.
    
    Parameters:
    -----------
    train : array
        Training dataset
    max_depth : int
        Maximum depth of tree
    min_size : int
        Minimum samples per node
        
    Returns:
    --------
    root : dict
        Root node of the tree
    """
    root = get_split(train)
    split_node(root, max_depth, min_size, 1)
    return root


def predict_single(node, row):
    """
    Make a prediction with a decision tree for a single sample.
    
    Parameters:
    -----------
    node : dict
        Decision tree
    row : array
        Sample to predict
        
    Returns:
    --------
    prediction : class label
        Predicted class
    """
    if row[node['index']] < node['value']:
        if isinstance(node['left'], dict):
            return predict_single(node['left'], row)
        else:
            return node['left']
    else:
        if isinstance(node['right'], dict):
            return predict_single(node['right'], row)
        else:
            return node['right']


class DecisionTreeClassifier:
    """
    Decision Tree Classifier.
    
    Parameters:
    -----------
    max_depth : int, default=5
        Maximum depth of the tree
    min_samples_split : int, default=2
        Minimum samples required to split a node
        
    Attributes:
    -----------
    tree : dict
        The decision tree structure
        
    Examples:
    ---------
    >>> X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    >>> y = np.array([0, 0, 1, 1])
    >>> clf = DecisionTreeClassifier(max_depth=3)
    >>> clf.fit(X, y)
    >>> predictions = clf.predict(X)
    """
    
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        
    def fit(self, X, y):
        """
        Build the decision tree from training data.
        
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
        y = np.array(y).reshape(-1, 1)
        
        # Combine X and y for tree building
        dataset = np.hstack((X, y)).tolist()
        
        # Build the tree
        self.tree = build_tree(dataset, self.max_depth, self.min_samples_split)
        
        return self
    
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
        if self.tree is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        
        # Handle single sample
        if X.ndim == 1:
            return predict_single(self.tree, X.tolist())
        
        # Handle multiple samples
        predictions = [predict_single(self.tree, row.tolist()) for row in X]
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
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing tree parameters
        """
        return {
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'tree': self.tree
        }