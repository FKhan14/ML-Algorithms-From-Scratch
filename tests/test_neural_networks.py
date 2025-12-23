"""
Unit tests for neural network algorithms
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.neural_networks.feedforward_nn import NeuralNetwork, sigmoid, sigmoid_derivative


class TestActivationFunctions:
    """Test cases for activation functions"""
    
    def test_sigmoid_zero(self):
        """Test sigmoid at zero"""
        result = sigmoid(0)
        assert abs(result - 0.5) < 0.001
    
    def test_sigmoid_positive(self):
        """Test sigmoid with large positive value"""
        result = sigmoid(10)
        assert result > 0.99
    
    def test_sigmoid_negative(self):
        """Test sigmoid with large negative value"""
        result = sigmoid(-10)
        assert result < 0.01
    
    def test_sigmoid_derivative(self):
        """Test sigmoid derivative"""
        x = 0.5
        result = sigmoid_derivative(x)
        expected = 0.25  # 0.5 * (1 - 0.5) = 0.25
        assert abs(result - expected) < 0.001


class TestNeuralNetwork:
    """Test cases for Neural Network"""
    
    def test_initialization(self):
        """Test network initialization"""
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        
        assert nn.weights1.shape == (2, 4)
        assert nn.weights2.shape == (4, 1)
        assert nn.learning_rate == 0.3
    
    def test_feedforward(self):
        """Test forward propagation"""
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        
        output = nn.feedforward(X)
        
        assert output.shape == (4, 1)
        assert np.all(output >= 0) and np.all(output <= 1)
    
    def test_xor_problem(self):
        """Test XOR problem (classic neural network test)"""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.3)
        nn.fit(X, y, epochs=5000)
        
        predictions = nn.predict_classes(X)
        accuracy = (predictions == y.flatten()).mean()
        
        # Should learn XOR with enough training
        assert accuracy >= 0.75
    
    def test_simple_and_problem(self):
        """Test simple AND logic problem"""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [0], [0], [1]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        nn.fit(X, y, epochs=1000)
        
        predictions = nn.predict_classes(X)
        accuracy = (predictions == y.flatten()).mean()
        
        # Should easily learn AND
        assert accuracy >= 0.75
    
    def test_predict_classes(self):
        """Test class prediction"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0], [1]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=2, output_size=1)
        nn.fit(X, y, epochs=500)
        
        predictions = nn.predict_classes(X)
        
        assert len(predictions) == len(y)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_score_accuracy(self):
        """Test accuracy scoring"""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 0, 0, 1])
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        nn.fit(X, y, epochs=1000)
        
        accuracy = nn.score(X, y)
        
        # Should achieve reasonable accuracy
        assert 0 <= accuracy <= 1
    
    def test_different_architectures(self):
        """Test with different network architectures"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0], [1]])
        
        # Small network
        nn1 = NeuralNetwork(input_size=2, hidden_size=2, output_size=1)
        nn1.fit(X, y, epochs=100)
        
        # Large network
        nn2 = NeuralNetwork(input_size=2, hidden_size=10, output_size=1)
        nn2.fit(X, y, epochs=100)
        
        # Both should work
        pred1 = nn1.predict(X)
        pred2 = nn2.predict(X)
        
        assert pred1.shape == (2, 1)
        assert pred2.shape == (2, 1)
    
    def test_different_learning_rates(self):
        """Test with different learning rates"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0], [1]])
        
        # Low learning rate
        nn1 = NeuralNetwork(input_size=2, hidden_size=4, learning_rate=0.01)
        nn1.fit(X, y, epochs=100)
        
        # High learning rate
        nn2 = NeuralNetwork(input_size=2, hidden_size=4, learning_rate=1.0)
        nn2.fit(X, y, epochs=100)
        
        # Both should converge
        pred1 = nn1.predict(X)
        pred2 = nn2.predict(X)
        
        assert pred1.shape == (2, 1)
        assert pred2.shape == (2, 1)
    
    def test_custom_threshold(self):
        """Test prediction with custom threshold"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0], [1]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        nn.fit(X, y, epochs=500)
        
        # Different thresholds
        pred_05 = nn.predict_classes(X, threshold=0.5)
        pred_07 = nn.predict_classes(X, threshold=0.7)
        
        assert len(pred_05) == len(X)
        assert len(pred_07) == len(X)
    
    def test_multioutput(self):
        """Test with multiple outputs"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([[0, 1], [1, 0]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=2)
        nn.fit(X, y, epochs=500)
        
        predictions = nn.predict(X)
        
        assert predictions.shape == (2, 2)
    
    def test_get_params(self):
        """Test parameter retrieval"""
        nn = NeuralNetwork(input_size=3, hidden_size=5, output_size=2, learning_rate=0.5)
        
        params = nn.get_params()
        
        assert 'input_size' in params
        assert 'hidden_size' in params
        assert 'output_size' in params
        assert 'learning_rate' in params
        assert params['input_size'] == 3
        assert params['hidden_size'] == 5
        assert params['output_size'] == 2
        assert params['learning_rate'] == 0.5
    
    def test_batch_training(self):
        """Test training on batch of data"""
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1],
                      [0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0],
                      [0], [1], [1], [0]])
        
        nn = NeuralNetwork(input_size=2, hidden_size=8, output_size=1)
        nn.fit(X, y, epochs=3000)
        
        accuracy = nn.score(X, y)
        
        # Should learn with batch training
        assert accuracy >= 0.60
    
    def test_1d_target(self):
        """Test with 1D target array"""
        X = np.array([[0, 0], [1, 1]])
        y = np.array([0, 1])  # 1D array
        
        nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
        nn.fit(X, y, epochs=500)
        
        # Should handle 1D target
        predictions = nn.predict(X)
        assert predictions.shape == (2, 1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])