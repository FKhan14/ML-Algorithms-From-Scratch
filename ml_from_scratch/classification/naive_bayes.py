"""
Naive Bayes Classifier Implementation from Scratch

Mathematical Background:
------------------------
Naive Bayes applies Bayes' Theorem with the "naive" assumption that
all features are independent given the class.

Bayes' Theorem:
    P(class|features) = P(features|class) * P(class) / P(features)

For classification, we maximize:
    P(class|features) ∝ P(features|class) * P(class)

The "naive" assumption allows us to compute:
    P(features|class) = P(f1|class) * P(f2|class) * ... * P(fn|class)

With Laplace smoothing (add-1 smoothing):
    P(feature=value|class) = (count + 1) / (total_count + num_unique_values)
"""

import numpy as np
import pandas as pd
from collections import defaultdict


class NaiveBayes:
    """
    Naive Bayes classifier for categorical features.
    
    This implementation uses Laplace (add-1) smoothing to handle
    unseen feature values.
    
    Parameters:
    -----------
    smoothing : float, default=1.0
        Laplace smoothing parameter (alpha)
        
    Attributes:
    -----------
    priors : dict
        Prior probabilities for each class
    likelihoods : dict
        Likelihood probabilities for each feature given each class
    classes : array
        Unique class labels
        
    Examples:
    ---------
    >>> X = pd.DataFrame({
    ...     'Temperature': ['Hot', 'Hot', 'Cold', 'Hot'],
    ...     'Humidity': ['High', 'High', 'Normal', 'Normal']
    ... })
    >>> y = pd.Series(['Sunny', 'Sunny', 'Snowy', 'Rainy'])
    >>> nb = NaiveBayes()
    >>> nb.fit(X, y)
    >>> predictions = nb.predict(X)
    """
    
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.priors = None
        self.likelihoods = None
        self.classes = None
        self.feature_names = None
        
    def _calculate_prior_probabilities(self, y):
        """
        Calculate prior probabilities for each class.
        
        P(class) = count(class) / total_count
        
        Parameters:
        -----------
        y : Series or array
            Target labels
            
        Returns:
        --------
        priors : dict
            Prior probability for each class
        """
        if isinstance(y, pd.Series):
            return y.value_counts(normalize=True).to_dict()
        else:
            unique, counts = np.unique(y, return_counts=True)
            total = len(y)
            return {cls: count/total for cls, count in zip(unique, counts)}
    
    def _calculate_likelihoods_with_smoothing(self, X, y):
        """
        Calculate likelihood probabilities with Laplace smoothing.
        
        P(feature=value|class) = (count + alpha) / (total_count + alpha * num_values)
        
        Parameters:
        -----------
        X : DataFrame or array
            Feature matrix
        y : Series or array
            Target labels
            
        Returns:
        --------
        likelihoods : dict
            Nested dictionary: likelihoods[feature][class][value] = probability
        """
        likelihoods = {}
        
        # Convert to DataFrame if needed
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        
        for column in X.columns:
            likelihoods[column] = {}
            
            for class_val in self.classes:
                # Get data for this class
                class_data = X[y == class_val][column]
                
                # Count occurrences of each value
                value_counts = class_data.value_counts().to_dict()
                
                # Total count with smoothing
                num_unique_values = len(X[column].unique())
                total_count = len(class_data) + self.smoothing * num_unique_values
                
                # Calculate probabilities with smoothing
                likelihoods[column][class_val] = defaultdict(
                    lambda: self.smoothing / total_count
                )
                
                for value, count in value_counts.items():
                    likelihoods[column][class_val][value] = (count + self.smoothing) / total_count
        
        return likelihoods
    
    def fit(self, X, y):
        """
        Fit the Naive Bayes classifier.
        
        Parameters:
        -----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            Training data
        y : Series or array-like, shape (n_samples,)
            Target labels
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        # Convert to DataFrame/Series if needed
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        
        self.feature_names = X.columns.tolist()
        self.classes = y.unique()
        
        # Calculate priors and likelihoods
        self.priors = self._calculate_prior_probabilities(y)
        self.likelihoods = self._calculate_likelihoods_with_smoothing(X, y)
        
        return self
    
    def _predict_single(self, x):
        """
        Predict class for a single sample.
        
        Parameters:
        -----------
        x : dict or Series
            Single sample features
            
        Returns:
        --------
        prediction : class label
            Predicted class
        """
        class_probabilities = {}
        
        for class_val in self.classes:
            # Start with prior probability
            prob = self.priors[class_val]
            
            # Multiply by likelihoods for each feature
            for feature in self.feature_names:
                feature_value = x[feature]
                prob *= self.likelihoods[feature][class_val][feature_value]
            
            class_probabilities[class_val] = prob
        
        # Return class with highest probability
        return max(class_probabilities, key=class_probabilities.get)
    
    def predict(self, X):
        """
        Predict class labels for samples.
        
        Parameters:
        -----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted class labels
        """
        if self.priors is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        # Convert to DataFrame if needed
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        
        predictions = []
        for _, row in X.iterrows():
            predictions.append(self._predict_single(row))
        
        return np.array(predictions)
    
    def predict_proba(self, X):
        """
        Predict class probabilities for samples.
        
        Parameters:
        -----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        probabilities : array, shape (n_samples, n_classes)
            Class probabilities
        """
        if self.priors is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        # Convert to DataFrame if needed
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        
        all_probabilities = []
        
        for _, row in X.iterrows():
            class_probabilities = {}
            
            for class_val in self.classes:
                # Start with prior probability
                prob = self.priors[class_val]
                
                # Multiply by likelihoods for each feature
                for feature in self.feature_names:
                    feature_value = row[feature]
                    prob *= self.likelihoods[feature][class_val][feature_value]
                
                class_probabilities[class_val] = prob
            
            # Normalize to get probabilities
            total = sum(class_probabilities.values())
            normalized_probs = [class_probabilities[c] / total for c in self.classes]
            all_probabilities.append(normalized_probs)
        
        return np.array(all_probabilities)
    
    def score(self, X, y):
        """
        Calculate accuracy score.
        
        Parameters:
        -----------
        X : DataFrame or array-like, shape (n_samples, n_features)
            Test samples
        y : Series or array-like, shape (n_samples,)
            True labels
            
        Returns:
        --------
        accuracy : float
            Accuracy score
        """
        if not isinstance(y, np.ndarray):
            y = np.array(y)
        
        predictions = self.predict(X)
        return (predictions == y).mean()
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing priors and model info
        """
        return {
            'priors': self.priors,
            'n_classes': len(self.classes) if self.classes is not None else 0,
            'n_features': len(self.feature_names) if self.feature_names is not None else 0,
            'smoothing': self.smoothing
        }