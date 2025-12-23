"""
Classification algorithms
"""

from .knn import KNearestNeighbors, KNN, euclidean_distance
from .naive_bayes import NaiveBayes
from .decision_tree import DecisionTreeClassifier, gini_index

__all__ = ['KNearestNeighbors', 'KNN', 'euclidean_distance', 'NaiveBayes', 'DecisionTreeClassifier', 'gini_index']
