"""
Feedforward Neural Network Implementation from Scratch

Mathematical Background:
------------------------
A neural network consists of:
- Input layer
- Hidden layer(s)
- Output layer

Forward Propagation:
    z = X @ W + b
    a = sigmoid(z)

Backpropagation (Gradient Descent):
    Error propagates backward to update weights
    ∂L/∂W = X^T @ error
    W = W - α * ∂L/∂W

Sigmoid Function:
    σ(x) = 1 / (1 + e^(-x))

Sigmoid Derivative:
    σ'(x) = σ(x) * (1 - σ(x))
"""

import numpy as np


def sigmoid(x):
    """
    Sigmoid activation function.
    
    Parameters:
    -----------
    x : array-like
        Input values
        
    Returns:
    --------
    array-like
        Sigmoid of input
    """
    return 1.0 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    """
    Derivative of sigmoid function.
    
    Parameters:
    -----------
    x : array-like
        Output of sigmoid function
        
    Returns:
    --------
    array-like
        Derivative values
    """
    return x * (1.0 - x)


class NeuralNetwork:
    """
    Feedforward Neural Network with one hidden layer.
    
    Parameters:
    -----------
    input_size : int
        Number of input features
    hidden_size : int, default=4
        Number of neurons in hidden layer
    output_size : int, default=1
        Number of output neurons
    learning_rate : float, default=0.3
        Learning rate for gradient descent
        
    Attributes:
    -----------
    weights1 : array, shape (input_size, hidden_size)
        Weights between input and hidden layer
    weights2 : array, shape (hidden_size, output_size)
        Weights between hidden and output layer
        
    Examples:
    ---------
    >>> X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> y = np.array([[0], [1], [1], [0]])
    >>> nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
    >>> nn.fit(X, y, epochs=5000)
    >>> predictions = nn.predict(X)
    """
    
    def __init__(self, input_size, hidden_size=4, output_size=1, learning_rate=0.3):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights randomly
        self.weights1 = np.random.rand(input_size, hidden_size)
        self.weights2 = np.random.rand(hidden_size, output_size)
        
        # Store for later use
        self.layer1 = None
        self.output = None
        
    def feedforward(self, X):
        """
        Forward propagation through the network.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
            
        Returns:
        --------
        output : array, shape (n_samples, output_size)
            Network output
        """
        self.layer1 = sigmoid(np.dot(X, self.weights1))
        self.output = sigmoid(np.dot(self.layer1, self.weights2))
        return self.output
    
    def backprop(self, X, y):
        """
        Backpropagation to update weights.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        y : array-like, shape (n_samples, output_size)
            Target values
        """
        # Calculate error
        error = 2 * (y - self.output)
        
        # Calculate gradients
        d_weights2 = np.dot(self.layer1.T, error * sigmoid_derivative(self.output))
        d_weights1 = np.dot(X.T, np.dot(error * sigmoid_derivative(self.output), 
                                        self.weights2.T) * sigmoid_derivative(self.layer1))
        
        # Update weights
        self.weights1 += self.learning_rate * d_weights1
        self.weights2 += self.learning_rate * d_weights2
    
    def fit(self, X, y, epochs=1000, verbose=False):
        """
        Train the neural network.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples, output_size)
            Target values
        epochs : int, default=1000
            Number of training iterations
        verbose : bool, default=False
            Whether to print training progress
            
        Returns:
        --------
        self : object
            Fitted estimator
        """
        X = np.array(X)
        y = np.array(y)
        
        # Ensure y is 2D
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        for epoch in range(epochs):
            # Forward pass
            self.feedforward(X)
            
            # Backward pass
            self.backprop(X, y)
            
            # Print progress
            if verbose and epoch % 1000 == 0:
                loss = np.mean(np.square(y - self.output))
                print(f'Epoch {epoch}: Loss = {loss:.4f}')
        
        return self
    
    def predict(self, X):
        """
        Predict using the neural network.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        predictions : array, shape (n_samples, output_size)
            Predicted values
        """
        X = np.array(X)
        return self.feedforward(X)
    
    def predict_classes(self, X, threshold=0.5):
        """
        Predict class labels (for binary classification).
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
        threshold : float, default=0.5
            Decision threshold
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted class labels (0 or 1)
        """
        predictions = self.predict(X)
        return (predictions >= threshold).astype(int).flatten()
    
    def score(self, X, y, threshold=0.5):
        """
        Calculate accuracy for classification.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True labels
        threshold : float, default=0.5
            Decision threshold
            
        Returns:
        --------
        accuracy : float
            Accuracy score
        """
        y = np.array(y)
        if y.ndim > 1:
            y = y.flatten()
        
        predictions = self.predict_classes(X, threshold)
        return (predictions == y).mean()
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        params : dict
            Dictionary containing model parameters
        """
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'learning_rate': self.learning_rate,
            'weights1_shape': self.weights1.shape,
            'weights2_shape': self.weights2.shape
        }