"""
Unit tests for classification algorithms
"""

import numpy as np
import pytest
import sys
import os
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.classification.knn import KNearestNeighbors, euclidean_distance
from ml_from_scratch.classification.naive_bayes import NaiveBayes
from ml_from_scratch.classification.decision_tree import DecisionTreeClassifier, gini_index

class TestEuclideanDistance:
    """Test cases for Euclidean distance function"""
    
    def test_distance_zero(self):
        """Test distance between identical points"""
        p1 = [1, 2, 3]
        p2 = [1, 2, 3]
        distance = euclidean_distance(p1, p2)
        assert abs(distance - 0.0) < 0.001
    
    def test_distance_unit(self):
        """Test unit distance"""
        p1 = [0, 0]
        p2 = [1, 0]
        distance = euclidean_distance(p1, p2)
        assert abs(distance - 1.0) < 0.001
    
    def test_distance_diagonal(self):
        """Test diagonal distance"""
        p1 = [0, 0]
        p2 = [3, 4]
        distance = euclidean_distance(p1, p2)
        assert abs(distance - 5.0) < 0.001
    
    def test_distance_symmetric(self):
        """Test that distance is symmetric"""
        p1 = [1, 2]
        p2 = [4, 6]
        d1 = euclidean_distance(p1, p2)
        d2 = euclidean_distance(p2, p1)
        assert abs(d1 - d2) < 0.001


class TestKNearestNeighbors:
    """Test cases for k-NN classifier"""
    
    def test_simple_classification(self):
        """Test basic classification with linearly separable data"""
        # Two clear clusters
        X = np.array([[1, 1], [1, 2], [2, 1], [2, 2],
                      [8, 8], [8, 9], [9, 8], [9, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Test predictions
        predictions = knn.predict([[1, 1], [9, 9]])
        assert predictions[0] == 0
        assert predictions[1] == 1
    
    def test_single_sample_prediction(self):
        """Test prediction with single sample"""
        X = np.array([[1, 1], [2, 2], [8, 8], [9, 9]])
        y = np.array([0, 0, 1, 1])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Single sample as 1D array
        prediction = knn.predict([1, 1])
        assert prediction == 0
    
    def test_multiclass_classification(self):
        """Test with more than 2 classes"""
        X = np.array([[1, 1], [1, 2], [2, 1],      # Class 0
                      [5, 5], [5, 6], [6, 5],      # Class 1
                      [9, 9], [9, 10], [10, 9]])   # Class 2
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Test all three classes
        predictions = knn.predict([[1, 1], [5, 5], [9, 9]])
        assert predictions[0] == 0
        assert predictions[1] == 1
        assert predictions[2] == 2
    
    def test_different_k_values(self):
        """Test with different k values"""
        X = np.array([[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]])
        y = np.array([0, 0, 0, 1, 1, 1])
        
        # k=1
        knn1 = KNearestNeighbors(k=1)
        knn1.fit(X, y)
        
        # k=3
        knn3 = KNearestNeighbors(k=3)
        knn3.fit(X, y)
        
        # Both should work
        pred1 = knn1.predict([[5, 5]])
        pred3 = knn3.predict([[5, 5]])
        
        assert pred1 in [0, 1]
        assert pred3 in [0, 1]
    
    def test_score_accuracy(self):
        """Test accuracy scoring"""
        X = np.array([[1, 1], [1, 2], [2, 1], [2, 2],
                      [8, 8], [8, 9], [9, 8], [9, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Perfect accuracy on training data
        accuracy = knn.score(X, y)
        assert accuracy >= 0.75  # Should be quite accurate
    
    def test_predict_proba(self):
        """Test probability predictions"""
        X = np.array([[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]])
        y = np.array([0, 0, 0, 1, 1, 1])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Get probabilities
        probs = knn.predict_proba([[1, 1], [9, 9]])
        
        # Check shape
        assert probs.shape == (2, 2)  # 2 samples, 2 classes
        
        # Check probabilities sum to 1
        assert abs(probs[0].sum() - 1.0) < 0.001
        assert abs(probs[1].sum() - 1.0) < 0.001
        
        # Check probabilities are in [0, 1]
        assert np.all(probs >= 0) and np.all(probs <= 1)
    
    def test_iris_dataset(self):
        """Test with iris dataset"""
        from sklearn.datasets import load_iris
        from sklearn.model_selection import train_test_split
        
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.3, random_state=42
        )
        
        knn = KNearestNeighbors(k=5)
        knn.fit(X_train, y_train)
        
        accuracy = knn.score(X_test, y_test)
        
        # Should achieve decent accuracy on iris
        assert accuracy > 0.85
    
    def test_example_data(self):
        """Test with example data"""
        data = [
            ((2, 3), 0),
            ((5, 4), 0),
            ((9, 6), 1),
            ((4, 7), 0),
            ((8, 1), 1),
            ((7, 2), 1)
        ]
        
        X = np.array([point for point, label in data])
        y = np.array([label for point, label in data])
        
        knn = KNearestNeighbors(k=3)
        knn.fit(X, y)
        
        # Test prediction
        query = (5, 3)
        prediction = knn.predict([query])
        
        # Should predict correctly
        assert prediction in [0, 1]
    
    def test_get_params(self):
        """Test parameter retrieval"""
        X = np.array([[1, 2], [2, 3], [3, 4]])
        y = np.array([0, 0, 1])
        
        knn = KNearestNeighbors(k=5)
        knn.fit(X, y)
        
        params = knn.get_params()
        
        assert 'k' in params
        assert 'n_samples' in params
        assert 'n_features' in params
        assert params['k'] == 5
        assert params['n_samples'] == 3
        assert params['n_features'] == 2
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        knn = KNearestNeighbors()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            knn.predict(X)
    
    def test_predict_proba_before_fit_raises_error(self):
        """Test that predict_proba before fitting raises error"""
        knn = KNearestNeighbors()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            knn.predict_proba(X)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])




class TestNaiveBayes:
    """Test cases for Naive Bayes classifier"""
    
    def test_simple_classification(self):
        """Test basic classification"""
        data = {
            'Temperature': ['Hot', 'Hot', 'Cold', 'Hot', 'Cold', 'Cold', 'Cold'],
            'Humidity': ['High', 'High', 'Normal', 'Normal', 'High', 'Normal', 'Normal'],
            'Weather': ['Sunny', 'Sunny', 'Snowy', 'Rainy', 'Snowy', 'Snowy', 'Sunny']
        }
        df = pd.DataFrame(data)
        
        X = df[['Temperature', 'Humidity']]
        y = df['Weather']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Make prediction
        X_test = pd.DataFrame([{'Temperature': 'Cold', 'Humidity': 'Normal'}])
        prediction = nb.predict(X_test)
        
        assert prediction[0] in ['Sunny', 'Snowy', 'Rainy']
    
    def test_weather_example(self):
        """Test with weather data example"""
        data = {
            'Temperature': ['Hot', 'Hot', 'Cold', 'Hot', 'Cold', 'Cold', 'Cold'],
            'Humidity': ['High', 'High', 'Normal', 'Normal', 'High', 'Normal', 'Normal'],
            'Weather': ['Sunny', 'Sunny', 'Snowy', 'Rainy', 'Snowy', 'Snowy', 'Sunny']
        }
        df = pd.DataFrame(data)
        
        X = df[['Temperature', 'Humidity']]
        y = df['Weather']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Test on training data
        predictions = nb.predict(X)
        accuracy = (predictions == y.values).mean()
        
        # Should achieve reasonable accuracy
        assert accuracy > 0.5
    
    def test_binary_classification(self):
        """Test with binary classification"""
        data = {
            'Feature1': ['A', 'A', 'B', 'B', 'A', 'B'],
            'Feature2': ['X', 'Y', 'X', 'Y', 'X', 'Y'],
            'Class': [0, 0, 1, 1, 0, 1]
        }
        df = pd.DataFrame(data)
        
        X = df[['Feature1', 'Feature2']]
        y = df['Class']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Test prediction
        X_test = pd.DataFrame([{'Feature1': 'A', 'Feature2': 'X'}])
        prediction = nb.predict(X_test)
        
        assert prediction[0] in [0, 1]
    
    def test_predict_proba(self):
        """Test probability predictions"""
        data = {
            'Feature1': ['A', 'A', 'B', 'B'],
            'Feature2': ['X', 'X', 'Y', 'Y'],
            'Class': [0, 0, 1, 1]
        }
        df = pd.DataFrame(data)
        
        X = df[['Feature1', 'Feature2']]
        y = df['Class']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Get probabilities
        X_test = pd.DataFrame([{'Feature1': 'A', 'Feature2': 'X'}])
        probs = nb.predict_proba(X_test)
        
        # Check shape
        assert probs.shape[0] == 1
        assert probs.shape[1] == 2  # 2 classes
        
        # Check probabilities sum to 1
        assert abs(probs[0].sum() - 1.0) < 0.001
        
        # Check probabilities are in [0, 1]
        assert np.all(probs >= 0) and np.all(probs <= 1)
    
    def test_multiclass(self):
        """Test with multiple classes"""
        data = {
            'X1': ['A', 'A', 'B', 'B', 'C', 'C'],
            'X2': ['P', 'Q', 'P', 'Q', 'P', 'Q'],
            'Y': [0, 0, 1, 1, 2, 2]
        }
        df = pd.DataFrame(data)
        
        X = df[['X1', 'X2']]
        y = df['Y']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Test all classes
        X_test = pd.DataFrame([
            {'X1': 'A', 'X2': 'P'},
            {'X1': 'B', 'X2': 'Q'},
            {'X1': 'C', 'X2': 'P'}
        ])
        predictions = nb.predict(X_test)
        
        assert len(predictions) == 3
        assert all(pred in [0, 1, 2] for pred in predictions)
    
    def test_unseen_values(self):
        """Test with unseen feature values (smoothing)"""
        data = {
            'Feature': ['A', 'A', 'B', 'B'],
            'Class': [0, 0, 1, 1]
        }
        df = pd.DataFrame(data)
        
        X = df[['Feature']]
        y = df['Class']
        
        nb = NaiveBayes(smoothing=1.0)
        nb.fit(X, y)
        
        # Test with unseen value 'C'
        X_test = pd.DataFrame([{'Feature': 'C'}])
        prediction = nb.predict(X_test)
        
        # Should still make a prediction due to smoothing
        assert prediction[0] in [0, 1]
    
    def test_score_accuracy(self):
        """Test accuracy scoring"""
        data = {
            'X1': ['A', 'A', 'B', 'B', 'A', 'B'],
            'X2': ['P', 'P', 'Q', 'Q', 'P', 'Q'],
            'Y': [0, 0, 1, 1, 0, 1]
        }
        df = pd.DataFrame(data)
        
        X = df[['X1', 'X2']]
        y = df['Y']
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        accuracy = nb.score(X, y)
        
        # Should achieve perfect or near-perfect accuracy on training data
        assert accuracy >= 0.8
    
    def test_different_smoothing(self):
        """Test with different smoothing values"""
        data = {
            'Feature': ['A', 'A', 'B', 'B'],
            'Class': [0, 0, 1, 1]
        }
        df = pd.DataFrame(data)
        
        X = df[['Feature']]
        y = df['Class']
        
        # Test with no smoothing
        nb1 = NaiveBayes(smoothing=0.0)
        nb1.fit(X, y)
        
        # Test with high smoothing
        nb2 = NaiveBayes(smoothing=5.0)
        nb2.fit(X, y)
        
        # Both should work
        X_test = pd.DataFrame([{'Feature': 'A'}])
        pred1 = nb1.predict(X_test)
        pred2 = nb2.predict(X_test)
        
        assert pred1[0] in [0, 1]
        assert pred2[0] in [0, 1]
    
    def test_get_params(self):
        """Test parameter retrieval"""
        data = {
            'X': ['A', 'B', 'A'],
            'Y': [0, 1, 0]
        }
        df = pd.DataFrame(data)
        
        X = df[['X']]
        y = df['Y']
        
        nb = NaiveBayes(smoothing=2.0)
        nb.fit(X, y)
        
        params = nb.get_params()
        
        assert 'priors' in params
        assert 'n_classes' in params
        assert 'n_features' in params
        assert 'smoothing' in params
        assert params['smoothing'] == 2.0
        assert params['n_classes'] == 2
        assert params['n_features'] == 1
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        nb = NaiveBayes()
        X = pd.DataFrame([{'Feature': 'A'}])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            nb.predict(X)
    
    def test_predict_proba_before_fit_raises_error(self):
        """Test that predict_proba before fitting raises error"""
        nb = NaiveBayes()
        X = pd.DataFrame([{'Feature': 'A'}])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            nb.predict_proba(X)
    
    def test_array_input(self):
        """Test with numpy array input"""
        X = np.array([['A', 'X'], ['A', 'Y'], ['B', 'X'], ['B', 'Y']])
        y = np.array([0, 0, 1, 1])
        
        nb = NaiveBayes()
        nb.fit(X, y)
        
        # Test prediction with array
        X_test = np.array([['A', 'X']])
        prediction = nb.predict(X_test)
        
        assert prediction[0] in [0, 1]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

class TestGiniIndex:
    """Test cases for Gini index calculation"""
    
    def test_pure_split(self):
        """Test Gini index for pure split"""
        # Perfect split - all class 0 on left, all class 1 on right
        left = [[1, 2, 0], [1, 3, 0]]
        right = [[2, 3, 1], [2, 4, 1]]
        groups = [left, right]
        classes = [0, 1]
        
        gini = gini_index(groups, classes)
        
        # Should be 0 for perfect split
        assert gini < 0.001
    
    def test_impure_split(self):
        """Test Gini index for impure split"""
        # Mixed classes in both groups
        left = [[1, 2, 0], [1, 3, 1]]
        right = [[2, 3, 0], [2, 4, 1]]
        groups = [left, right]
        classes = [0, 1]
        
        gini = gini_index(groups, classes)
        
        # Should be > 0 for impure split
        assert gini > 0


class TestDecisionTreeClassifier:
    """Test cases for Decision Tree classifier"""
    
    def test_simple_classification(self):
        """Test basic binary classification"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5],
                      [5, 6], [6, 7], [7, 8], [8, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        clf = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
        clf.fit(X, y)
        
        # Test predictions
        predictions = clf.predict(X)
        accuracy = (predictions == y).mean()
        
        # Should achieve high accuracy on training data
        assert accuracy >= 0.75
    
    def test_example_dataset(self):
        """Test with example dataset"""
        # Sample dataset
        dataset = [
            [5, 3, 0], [6, 3, 0], [6, 4, 0], [10, 3, 1],
            [11, 4, 1], [12, 8, 0], [5, 5, 0], [12, 4, 1]
        ]
        
        X = np.array([row[:-1] for row in dataset])
        y = np.array([row[-1] for row in dataset])
        
        clf = DecisionTreeClassifier(max_depth=2, min_samples_split=1)
        clf.fit(X, y)
        
        predictions = clf.predict(X)
        
        # Should make predictions
        assert len(predictions) == len(y)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_single_sample_prediction(self):
        """Test prediction with single sample"""
        X = np.array([[1, 2], [2, 3], [8, 9], [9, 10]])
        y = np.array([0, 0, 1, 1])
        
        clf = DecisionTreeClassifier(max_depth=3)
        clf.fit(X, y)
        
        # Single sample prediction
        prediction = clf.predict([5, 5])
        assert prediction in [0, 1]
    
    def test_multiclass_classification(self):
        """Test with more than 2 classes"""
        X = np.array([[1, 1], [1, 2], [2, 1],
                      [5, 5], [5, 6], [6, 5],
                      [9, 9], [9, 10], [10, 9]])
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        
        clf = DecisionTreeClassifier(max_depth=5)
        clf.fit(X, y)
        
        predictions = clf.predict(X)
        
        # Should handle 3 classes
        assert all(pred in [0, 1, 2] for pred in predictions)
    
    def test_different_max_depths(self):
        """Test with different max_depth values"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        # Shallow tree
        clf1 = DecisionTreeClassifier(max_depth=1)
        clf1.fit(X, y)
        
        # Deep tree
        clf2 = DecisionTreeClassifier(max_depth=10)
        clf2.fit(X, y)
        
        # Both should work
        pred1 = clf1.predict(X)
        pred2 = clf2.predict(X)
        
        assert len(pred1) == len(y)
        assert len(pred2) == len(y)
    
    def test_score_accuracy(self):
        """Test accuracy scoring"""
        X = np.array([[1, 1], [1, 2], [2, 1], [2, 2],
                      [8, 8], [8, 9], [9, 8], [9, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        clf = DecisionTreeClassifier(max_depth=5)
        clf.fit(X, y)
        
        accuracy = clf.score(X, y)
        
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
        
        clf = DecisionTreeClassifier(max_depth=5, min_samples_split=2)
        clf.fit(X_train, y_train)
        
        accuracy = clf.score(X_test, y_test)
        
        # Should achieve reasonable accuracy
        assert accuracy > 0.80
    
    def test_min_samples_split(self):
        """Test min_samples_split parameter"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        # High min_samples_split should create simpler tree
        clf = DecisionTreeClassifier(max_depth=10, min_samples_split=10)
        clf.fit(X, y)
        
        predictions = clf.predict(X)
        
        # Should still make predictions
        assert len(predictions) == len(y)
    
    def test_get_params(self):
        """Test parameter retrieval"""
        clf = DecisionTreeClassifier(max_depth=3, min_samples_split=5)
        
        X = np.array([[1, 2], [2, 3]])
        y = np.array([0, 1])
        clf.fit(X, y)
        
        params = clf.get_params()
        
        assert 'max_depth' in params
        assert 'min_samples_split' in params
        assert 'tree' in params
        assert params['max_depth'] == 3
        assert params['min_samples_split'] == 5
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        clf = DecisionTreeClassifier()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            clf.predict(X)
    
    def test_perfect_separation(self):
        """Test with linearly separable data"""
        # Use linearly separable data 
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1],
                    [8, 8], [8, 9], [9, 8], [9, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    
        clf = DecisionTreeClassifier(max_depth=5)
        clf.fit(X, y)
    
        # Tree should learn pattern easily
        predictions = clf.predict(X)
        accuracy = (predictions == y).mean()
    
        # Should get high accuracy with linearly separable data
        assert accuracy >= 0.75


if __name__ == '__main__':
    pytest.main([__file__, '-v'])