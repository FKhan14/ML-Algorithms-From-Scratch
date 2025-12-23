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