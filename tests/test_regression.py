"""
Unit tests for regression algorithms

Tests the implementations from Document 2
"""

import numpy as np
import pytest
import sys
import os
# Add parent directory to path so we can import our module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.regression.linear_regression import LinearRegression, SimpleLinearRegression
from ml_from_scratch.regression.logistic_regression import LogisticRegression, sigmoid

class TestLinearRegression:
    """Test cases for Multiple Linear Regression"""
    
    def test_simple_fit_predict(self):
        """Test basic fit and predict functionality"""
        X = np.array([[1], [2], [3], [4], [5]])
        y = np.array([2, 4, 6, 8, 10])
        
        model = LinearRegression()
        model.fit(X, y)
        predictions = model.predict(X)
        
        # Should predict perfectly for perfect linear data
        np.testing.assert_array_almost_equal(predictions, y, decimal=10)
        
    def test_multiple_features(self):
        """Test with multiple features (from Document 2 example)"""
        # Example from YOUR Document 2
        X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
        y = np.array([6, 8, 9, 11])
        
        model = LinearRegression()
        model.fit(X, y)
        predictions = model.predict(X)
        
        # Check predictions are reasonable
        assert len(predictions) == len(y)
        assert model.score(X, y) > 0.9  # Should have good fit
        
    def test_housing_example(self):
        """Test with housing data from YOUR Document 2"""
        # Exact example from YOUR Document 2
        housing_data = np.array([[1800, 3], [2400, 4], [1416, 2], [3000, 5]])
        prices = np.array([350000, 475000, 230000, 640000])
        
        model = LinearRegression()
        model.fit(housing_data, prices)
        
        # Should fit the data well
        r2 = model.score(housing_data, prices)
        assert r2 > 0.85  # Good fit
        assert model.coefficients is not None
        assert model.intercept is not None
    
    def test_r2_score_perfect_fit(self):
        """Test R² score calculation with perfect linear relationship"""
        X = np.array([[1], [2], [3], [4], [5]])
        y = np.array([2, 4, 6, 8, 10])
        
        model = LinearRegression()
        model.fit(X, y)
        score = model.score(X, y)
        
        # Perfect linear relationship should give R² ≈ 1
        assert score > 0.99
        
    def test_no_intercept(self):
        """Test model without intercept"""
        X = np.array([[1], [2], [3], [4]])
        y = np.array([2, 4, 6, 8])
        
        model = LinearRegression(fit_intercept=False)
        model.fit(X, y)
        
        assert model.intercept == 0
        assert model.coefficients is not None
        
    def test_get_params(self):
        """Test parameter retrieval"""
        X = np.array([[1, 2], [2, 4], [3, 5]])  
        y = np.array([5, 7, 9])
        
        model = LinearRegression()
        model.fit(X, y)
        params = model.get_params()
        
        assert 'coefficients' in params
        assert 'intercept' in params
        assert params['coefficients'] is not None
        assert params['intercept'] is not None
        
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises an error"""
        model = LinearRegression()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            model.predict(X)


class TestSimpleLinearRegression:
    """Test cases for Simple Linear Regression"""
    
    def test_perfect_linear(self):
        """Test with perfect linear relationship (from YOUR Document 2)"""
        # Example similar to YOUR Document 2
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        model = SimpleLinearRegression()
        model.fit(x, y)
        
        # y = 2x + 0, so slope=2, intercept=0
        assert abs(model.slope - 2.0) < 0.001
        assert abs(model.intercept - 0.0) < 0.001
        
    def test_with_intercept(self):
        """Test with non-zero intercept"""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([3, 5, 7, 9, 11])  # y = 2x + 1
        
        model = SimpleLinearRegression()
        model.fit(x, y)
        
        assert abs(model.slope - 2.0) < 0.001
        assert abs(model.intercept - 1.0) < 0.001
        
    def test_predict(self):
        """Test prediction functionality"""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([3, 5, 7, 9, 11])
        
        model = SimpleLinearRegression()
        model.fit(x, y)
        
        # Test prediction on new data
        new_x = np.array([6, 7, 8])
        predictions = model.predict(new_x)
        
        assert len(predictions) == 3
        
        # Should follow linear pattern (y = 2x + 1)
        expected = np.array([13, 15, 17])
        np.testing.assert_array_almost_equal(predictions, expected, decimal=10)
        
    def test_r2_score(self):
        """Test R² score calculation"""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        model = SimpleLinearRegression()
        model.fit(x, y)
        score = model.score(x, y)
        
        # Perfect fit should give R² = 1.0
        assert abs(score - 1.0) < 0.001
        
    def test_get_params(self):
        """Test parameter retrieval"""
        x = np.array([1, 2, 3])
        y = np.array([2, 4, 6])
        
        model = SimpleLinearRegression()
        model.fit(x, y)
        params = model.get_params()
        
        assert 'slope' in params
        assert 'intercept' in params
        assert params['slope'] is not None
        assert params['intercept'] is not None
        
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises an error"""
        model = SimpleLinearRegression()
        x = np.array([1, 2, 3])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            model.predict(x)


class TestRegressionComparison:
    """Compare Simple and Multiple Linear Regression on 1D data"""
    
    def test_both_models_same_result(self):
        """Both models should give same results for 1D data"""
        x = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        # Simple Linear Regression
        simple_model = SimpleLinearRegression()
        simple_model.fit(x, y)
        simple_pred = simple_model.predict(x)
        
        # Multiple Linear Regression (with 1 feature)
        X = x.reshape(-1, 1)
        multiple_model = LinearRegression()
        multiple_model.fit(X, y)
        multiple_pred = multiple_model.predict(X)
        
        # Both should give same predictions
        np.testing.assert_array_almost_equal(simple_pred, multiple_pred, decimal=10)


if __name__ == '__main__':
    # Run tests with verbose output
    pytest.main([__file__, '-v'])


class TestSigmoidFunction:
    """Test cases for sigmoid function"""
    
    def test_sigmoid_zero(self):
        """Test sigmoid at zero"""
        result = sigmoid(0)
        assert abs(result - 0.5) < 0.001
    
    def test_sigmoid_positive(self):
        """Test sigmoid with positive values"""
        result = sigmoid(10)
        assert result > 0.99
    
    def test_sigmoid_negative(self):
        """Test sigmoid with negative values"""
        result = sigmoid(-10)
        assert result < 0.01
    
    def test_sigmoid_array(self):
        """Test sigmoid with array input"""
        x = np.array([0, 1, -1])
        result = sigmoid(x)
        assert len(result) == 3
        assert abs(result[0] - 0.5) < 0.001


class TestLogisticRegression:
    """Test cases for Logistic Regression"""
    
    def test_simple_binary_classification(self):
        """Test basic binary classification"""
        # Simple linearly separable data
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5], 
                      [5, 6], [6, 7], [7, 8], [8, 9]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=5000)
        model.fit(X, y)
        
        # Should achieve good accuracy on training data
        accuracy = model.score(X, y)
        assert accuracy >= 0.75
    
    def test_predict_proba(self):
        """Test probability predictions"""
        X = np.array([[1, 2], [2, 3], [8, 9], [9, 10]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=3000)
        model.fit(X, y)
        
        probs = model.predict_proba(X)
        
        # Check probabilities are between 0 and 1
        assert np.all(probs >= 0) and np.all(probs <= 1)
        
        # First samples should have lower probability
        assert probs[0] < probs[2]
    
    def test_predict_binary(self):
        """Test binary predictions"""
        X = np.array([[1, 1], [2, 2], [8, 8], [9, 9]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=3000)
        model.fit(X, y)
        
        predictions = model.predict(X)
        
        # Should predict correct classes
        assert predictions[0] == 0
        assert predictions[1] == 0
        assert predictions[2] == 1
        assert predictions[3] == 1
    
    def test_multivariate_normal_data(self):
        """Test with data from document example"""
        # Generate data similar to document example
        np.random.seed(0)
        num_observations = 100
        x1 = np.random.multivariate_normal([0, 0], [[1, .75], [.75, 1]], num_observations)
        x2 = np.random.multivariate_normal([1, 4], [[1, .75], [.75, 1]], num_observations)
        X = np.vstack((x1, x2)).astype(np.float32)
        y = np.hstack((np.zeros(num_observations), np.ones(num_observations)))
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=10000)
        model.fit(X, y)
        
        accuracy = model.score(X, y)
        
        # Should achieve reasonable accuracy
        assert accuracy > 0.80
    
    def test_loss_decreases(self):
        """Test that loss decreases during training"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=1000)
        model.fit(X, y)
        
        # Loss should decrease
        assert model.loss_history[-1] < model.loss_history[0]
    
    def test_no_intercept(self):
        """Test model without intercept"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=1000, 
                                   fit_intercept=False)
        model.fit(X, y)
        
        # Should still work
        predictions = model.predict(X)
        assert len(predictions) == len(y)
    
    def test_custom_threshold(self):
        """Test prediction with custom threshold"""
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=1000)
        model.fit(X, y)
        
        # Different thresholds should give different results
        pred_05 = model.predict(X, threshold=0.5)
        pred_07 = model.predict(X, threshold=0.7)
        
        assert len(pred_05) == len(pred_07)
    
    def test_get_params(self):
        """Test parameter retrieval"""
        X = np.array([[1, 2], [2, 3], [3, 4]])
        y = np.array([0, 0, 1])
        
        model = LogisticRegression(learning_rate=0.1, num_iterations=100)
        model.fit(X, y)
        
        params = model.get_params()
        
        assert 'theta' in params
        assert 'loss_history' in params
        assert params['theta'] is not None
        assert len(params['loss_history']) == 100
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises error"""
        model = LogisticRegression()
        X = np.array([[1, 2]])
        
        with pytest.raises(ValueError, match="Model has not been fitted"):
            model.predict_proba(X)