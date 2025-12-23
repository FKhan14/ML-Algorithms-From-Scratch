# ML Algorithms From Scratch

A comprehensive implementation of 10+ machine learning algorithms from scratch in Python, with mathematical explanations and performance comparisons against scikit-learn.

## Project Goals

- Implement core ML algorithms without using high-level libraries
- Provide clear mathematical explanations for each algorithm
- Compare performance and accuracy with scikit-learn implementations
- Offer educational examples and use cases

## Implemented Algorithms

### Regression
- **Linear Regression** (Simple & Multiple)
- **Logistic Regression**
- **Gradient Descent** (Batch, SGD, Mini-Batch)

### Classification
- **k-Nearest Neighbors (k-NN)**
- **Naive Bayes**
- **Decision Trees**

### Clustering
- **k-Means Clustering**
- **Mini-Batch k-Means**
- **DBSCAN**
- **Principal Component Analysis (PCA)**

### Ensemble Methods
- **Bagging**
- **Random Forest**
- **AdaBoost**
- **Stacking**

### Neural Networks
- **Perceptron**
- **Multi-Layer Feedforward Neural Network**
- **Activation Functions** (Sigmoid, ReLU, Tanh, Softplus)

### Optimization Algorithms
- **Stochastic Gradient Descent (SGD)**
- **Momentum**
- **RMSProp**
- **ADAM**

## Installation
```bash
git clone https://github.com/yourusername/ml-algorithms-from-scratch.git
cd ml-algorithms-from-scratch
pip install -r requirements.txt
```

## Quick Start
```python
from ml_from_scratch.regression import LinearRegression
import numpy as np

# Linear Regression Example
X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
y = np.array([6, 8, 9, 11])

model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)
print(f"R² Score: {model.score(X, y)}")
```

## Testing
```bash
pytest tests/ -v
```

## License

MIT License - feel free to use this code for learning and projects.