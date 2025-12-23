"""
Linear Regression Implementation from Scratch

Mathematical Background:
------------------------
Simple Linear Regression: y = mx + b
    where m = Σ((x - mean_x) * (y - mean_y)) / Σ((x - mean_x)²)
          b = mean_y - m * mean_x

Multiple Linear Regression: y = X @ β
    where β = (X^T @ X)^(-1) @ X^T @ y

Performance Metric: R² Score
    R² = 1 - (SS_residual / SS_total)
    where SS_residual = Σ(y - y_pred)²
          SS_total = Σ(y - y_mean)²
"""

import numpy as np


class LinearRegression:
    """
    Multiple Linear Regression using the Normal Equation method.
    
    This implementation calculates the optimal coefficients using:
    β = (X^T @ X)^(-1) @ X^T @ y
    
    Parameters:
    -----------
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
        
    Attributes:
    -----------
    coefficients : array of shape (n_features,)
        Estimated coefficients for the linear regression problem.
    intercept : float
        Independent term in the linear model.
        
    Examples:
    ---------
    >>> X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
    >>> y = np.array([6, 8, 9, 11])
    >>> model = LinearRegression()
    >>> model.fit(X, y)
    >>> predictions = model.predict(X)
    >>> print(f"R² Score: {model.score(X, y)}")
    """
    
    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.coefficients = None
        self.intercept = None
        
    def fit(self, X, y):
        """
        Fit the linear regression model using the Normal Equation.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        
        # Add intercept column if needed
        if self.fit_intercept:
            ones = np.ones(shape=(len(X), 1))
            X = np.append(ones, X, axis=1)
        
        # Normal equation: β = (X^T @ X)^(-1) @ X^T @ y
        beta = np.linalg.inv(X.T @ X) @ X.T @ y
        
        if self.fit_intercept:
            self.intercept = beta[0]
            self.coefficients = beta[1:]
        else:
            self.intercept = 0
            self.coefficients = beta
            
        return self
    
    def predict(self, X):
        """
        Predict using the linear model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples
            
        Returns:
        --------
        y_pred : array, shape (n_samples,)
            Predicted values
        """
        if self.coefficients is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        X = np.array(X, dtype=np.float64)
        
        if self.fit_intercept:
            ones = np.ones(shape=(len(X), 1))
            X = np.append(ones, X, axis=1)
            beta = np.concatenate([[self.intercept], self.coefficients])
        else:
            beta = self.coefficients
            
        return X @ beta
    
    def score(self, X, y):
        """
        Calculate R² (coefficient of determination).
        
        R² = 1 - (SS_residual / SS_total)
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True values
            
        Returns:
        --------
        r2_score : float
            R² score (best possible score is 1.0)
        """
        y = np.array(y, dtype=np.float64)
        predictions = self.predict(X)
        
        ss_residual = np.sum(np.square(y - predictions))
        ss_total = np.sum(np.square(y - np.mean(y)))
        
        r2_score = 1 - (ss_residual / ss_total)
        return r2_score
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing coefficients and intercept
        """
        return {
            'coefficients': self.coefficients,
            'intercept': self.intercept
        }


class SimpleLinearRegression:
    """
    Simple Linear Regression for one feature: y = mx + b
    
    Uses direct formulas for slope and intercept calculation.
    
    Parameters:
    -----------
    None
    
    Attributes:
    -----------
    slope : float
        The slope (m) of the regression line
    intercept : float
        The y-intercept (b) of the regression line
        
    Examples:
    ---------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = np.array([2, 4, 6, 8, 10])
    >>> model = SimpleLinearRegression()
    >>> model.fit(x, y)
    >>> print(f"Equation: y = {model.slope}x + {model.intercept}")
    """
    
    def __init__(self):
        self.slope = None
        self.intercept = None
        
    def fit(self, x, y):
        """
        Fit simple linear regression.
        
        Formula:
        m = Σ((x - mean_x) * (y - mean_y)) / Σ((x - mean_x)²)
        b = mean_y - m * mean_x
        
        Parameters:
        -----------
        x : array-like, shape (n_samples,)
            Single feature values
        y : array-like, shape (n_samples,)
            Target values
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        x = np.array(x, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        
        mean_x = np.mean(x)
        mean_y = np.mean(y)
        
        # Calculate slope
        self.slope = np.sum((x - mean_x) * (y - mean_y)) / np.sum((x - mean_x) ** 2)
        
        # Calculate intercept
        self.intercept = mean_y - (self.slope * mean_x)
        
        return self
    
    def predict(self, x):
        """
        Predict using the simple linear model.
        
        Uses: y = mx + b
        
        Parameters:
        -----------
        x : array-like, shape (n_samples,)
            Samples
            
        Returns:
        --------
        y_pred : array, shape (n_samples,)
            Predicted values
        """
        if self.slope is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        x = np.array(x, dtype=np.float64)
        return self.intercept + self.slope * x
    
    def score(self, x, y):
        """
        Calculate R² score.
        
        Parameters:
        -----------
        x : array-like, shape (n_samples,)
            Test samples
        y : array-like, shape (n_samples,)
            True values
            
        Returns:
        --------
        r2_score : float
            R² score
        """
        y = np.array(y, dtype=np.float64)
        predictions = self.predict(x)
        
        ss_residual = np.sum(np.square(y - predictions))
        ss_total = np.sum(np.square(y - np.mean(y)))
        
        return 1 - (ss_residual / ss_total)
    
    def get_params(self):
        """Get the slope and intercept."""
        return {
            'slope': self.slope,
            'intercept': self.intercept
        }
