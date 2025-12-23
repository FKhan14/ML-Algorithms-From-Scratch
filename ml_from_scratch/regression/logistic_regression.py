"""
Logistic Regression Implementation from Scratch

Mathematical Background:
------------------------
Logistic Regression uses the sigmoid function to map predictions to probabilities:
    sigmoid(z) = 1 / (1 + e^(-z))
    where z = X @ θ

Cost Function (Binary Cross-Entropy):
    J(θ) = -[y*log(h) + (1-y)*log(1-h)]
    where h = sigmoid(X @ θ)

Gradient Descent Update:
    θ = θ - α * (X^T @ (h - y)) / m
    where α is the learning rate and m is the number of samples

Based on Document 2 - Logistic Regression section
"""

import numpy as np


def sigmoid(z):
    """
    Sigmoid activation function.
    
    Maps any real-valued number to the range [0, 1].
    
    Parameters:
    -----------
    z : array-like
        Input values
        
    Returns:
    --------
    array-like
        Sigmoid of input values
    """
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    """
    Logistic Regression classifier using Gradient Descent.
    
    This implementation uses gradient descent to minimize the binary
    cross-entropy loss function.
    
    Parameters:
    -----------
    learning_rate : float, default=0.01
        Learning rate for gradient descent
    num_iterations : int, default=1000
        Number of iterations for gradient descent
    fit_intercept : bool, default=True
        Whether to add an intercept term
    verbose : bool, default=False
        Whether to print loss during training
        
    Attributes:
    -----------
    theta : array of shape (n_features + 1,) or (n_features,)
        Model parameters (weights)
    loss_history : list
        History of loss values during training
        
    Examples:
    ---------
    >>> X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    >>> y = np.array([0, 0, 1, 1])
    >>> model = LogisticRegression(learning_rate=0.1, num_iterations=1000)
    >>> model.fit(X, y)
    >>> predictions = model.predict(X)
    """
    
    def __init__(self, learning_rate=0.01, num_iterations=1000, 
                 fit_intercept=True, verbose=False):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.theta = None
        self.loss_history = []
        
    def _add_intercept(self, X):
        """Add intercept column to feature matrix."""
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)
    
    def _compute_loss(self, h, y):
        """
        Compute binary cross-entropy loss.
        
        Loss = -[y*log(h) + (1-y)*log(1-h)]
        """
        epsilon = 1e-10  # To avoid log(0)
        return (-y * np.log(h + epsilon) - (1 - y) * np.log(1 - h + epsilon)).mean()
    
    def fit(self, X, y):
        """
        Fit the logistic regression model using gradient descent.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values (0 or 1)
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        
        # Add intercept if needed
        if self.fit_intercept:
            X = self._add_intercept(X)
        
        # Initialize weights
        self.theta = np.zeros(X.shape[1])
        
        # Gradient descent
        for i in range(self.num_iterations):
            # Forward pass
            z = np.dot(X, self.theta)
            h = sigmoid(z)
            
            # Compute gradient
            gradient = np.dot(X.T, (h - y)) / y.size
            
            # Update weights
            self.theta = self.theta - self.learning_rate * gradient
            
            # Compute and store loss
            loss = self._compute_loss(h, y)
            self.loss_history.append(loss)
            
            # Print progress
            if self.verbose and i % 1000 == 0:
                print(f'Iteration {i}: Loss = {loss:.4f}')
        
        return self
    
    def predict_proba(self, X):
        """
        Predict class probabilities.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples
            
        Returns:
        --------
        probabilities : array, shape (n_samples,)
            Probability of the positive class
        """
        if self.theta is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X, dtype=np.float64)
        
        # Add intercept if needed
        if self.fit_intercept:
            X = self._add_intercept(X)
        
        return sigmoid(np.dot(X, self.theta))
    
    def predict(self, X, threshold=0.5):
        """
        Predict class labels.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples
        threshold : float, default=0.5
            Decision threshold for classification
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted class labels (0 or 1)
        """
        return (self.predict_proba(X) >= threshold).astype(int)
    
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
            Dictionary containing theta and loss history
        """
        return {
            'theta': self.theta,
            'loss_history': self.loss_history
        }


def sigmoid_derivative(x):
    """
    Derivative of sigmoid function.
    
    Used in backpropagation for neural networks.
    
    Parameters:
    -----------
    x : array-like
        Input values (output of sigmoid function)
        
    Returns:
    --------
    array-like
        Derivative values
    """
    return x * (1.0 - x)