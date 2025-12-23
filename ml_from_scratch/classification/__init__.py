"""
Classification algorithms
"""

from .knn import KNearestNeighbors, KNN, euclidean_distance
from .naive_bayes import NaiveBayes

__all__ = ['KNearestNeighbors', 'KNN', 'euclidean_distance', 'NaiveBayes']
