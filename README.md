# ML Algorithms From Scratch

A comprehensive implementation of 8 machine learning algorithms from scratch in Python, with mathematical explanations and 80+ unit tests. Built with pure NumPy to demonstrate deep understanding of ML fundamentals.

## Overview

This project implements core machine learning algorithms without using high-level libraries like scikit-learn, demonstrating:
- Deep understanding of algorithm internals
- Mathematical foundations of machine learning
- Software engineering best practices
- Production-quality code with comprehensive testing

## Implemented Algorithms

### Regression (2 algorithms)
- **Linear Regression** - Normal equation method for continuous value prediction
- **Logistic Regression** - Gradient descent for binary classification

### Classification (3 algorithms)
- **k-Nearest Neighbors (k-NN)** - Instance-based learning with Euclidean distance
- **Naive Bayes** - Probabilistic classifier with Laplace smoothing
- **Decision Trees** - Recursive partitioning with Gini impurity

### Clustering (1 algorithm)
- **k-Means** - Centroid-based clustering for unsupervised learning

### Ensemble Methods (1 algorithm)
- **Random Forest** - Bootstrap aggregating with multiple decision trees

### Neural Networks (1 algorithm)
- **Feedforward Neural Network** - Backpropagation with sigmoid activation

## Installation

```bash
git clone https://github.com/yourusername/ML-Algorithms-From-Scratch.git
cd ML-Algorithms-From-Scratch
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### Linear Regression Example
```python
from ml_from_scratch.regression import LinearRegression
import numpy as np

X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
y = np.array([6, 8, 9, 11])

model = LinearRegression()
model.fit(X, y)
print(f"R² Score: {model.score(X, y):.4f}")
```

### Random Forest Example
```python
from ml_from_scratch.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42
)

rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
print(f"Accuracy: {rf.score(X_test, y_test):.2%}")
```

### Neural Network Example
```python
from ml_from_scratch.neural_networks import NeuralNetwork
import numpy as np

# XOR problem (non-linearly separable)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1)
nn.fit(X, y, epochs=5000)
print(f"Accuracy: {nn.score(X, y.flatten()):.2%}")
```

## Testing

Run the complete test suite (80+ tests):

```bash
# All tests
pytest tests/ -v

# Specific test files
pytest tests/test_regression.py -v
pytest tests/test_classification.py -v
pytest tests/test_clustering.py -v
pytest tests/test_ensemble.py -v
pytest tests/test_neural_networks.py -v
```

## Benchmarks

Compare performance against scikit-learn:

```bash
python benchmarks/compare_with_sklearn.py
```

Run complete examples:

```bash
python examples/complete_walkthrough.py
```

## Performance Comparison

Results on Iris dataset with default parameters:

| Algorithm | Our Implementation | scikit-learn | Status |
|-----------|-------------------|--------------|---------|
| Linear Regression | R² = 0.9950 | R² = 0.9950 | Exact match |
| Logistic Regression | Acc = 93.33% | Acc = 95.00% | Close match |
| k-Nearest Neighbors | Acc = 95.56% | Acc = 95.56% | Exact match |
| Decision Tree | Acc = 95.56% | Acc = 93.33% | Close match |
| k-Means | Inertia = 78.94 | Inertia = 78.85 | Close match |
| Random Forest | Acc = 95.56% | Acc = 95.56% | Exact match |

## Project Structure

```
ML-Algorithms-From-Scratch/
├── ml_from_scratch/              # Core algorithm implementations
│   ├── regression/               # Linear & Logistic Regression
│   ├── classification/           # k-NN, Naive Bayes, Decision Trees
│   ├── clustering/               # k-Means
│   ├── ensemble/                 # Random Forest
│   └── neural_networks/          # Feedforward Neural Network
├── tests/                        # 80+ unit tests
├── examples/                     # Usage demonstrations
├── benchmarks/                   # Performance comparisons
├── README.md
├── requirements.txt
└── setup.py
```

## Test Coverage

Total: 80+ tests passing

- test_regression.py: 18 tests
- test_classification.py: 40+ tests
- test_clustering.py: 15 tests
- test_ensemble.py: 14 tests
- test_neural_networks.py: 14 tests

## Mathematical Foundations

Each algorithm implementation includes:
- Mathematical formulas in docstrings
- Step-by-step implementation details
- Convergence criteria and stopping conditions
- Performance metrics (R², accuracy, inertia)

Example from Linear Regression:
```python
"""
Multiple Linear Regression: y = X @ β
where β = (X^T @ X)^(-1) @ X^T @ y

Performance Metric: R² Score
R² = 1 - (SS_residual / SS_total)
"""
```

## Key Features

- Pure NumPy implementation (no scikit-learn for core algorithms)
- Comprehensive unit testing with edge cases
- Performance benchmarks against scikit-learn
- Clear mathematical documentation
- Consistent API (.fit(), .predict(), .score() interface)
- Real-world usage examples

## Dependencies

- numpy >= 1.21.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0 (for benchmarks only)
- pytest >= 7.0.0 (for testing)

## Author

Built to demonstrate deep understanding of machine learning fundamentals and algorithm implementation from first principles.