"""
Regression algorithms
"""

from .linear_regression import LinearRegression, SimpleLinearRegression
from .logistic_regression import LogisticRegression, sigmoid

__all__ = ['LinearRegression', 'SimpleLinearRegression', 'LogisticRegression', 'sigmoid']