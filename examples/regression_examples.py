"""
Linear Regression Examples
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml_from_scratch.regression.linear_regression import LinearRegression, SimpleLinearRegression


def example1_simple_linear():
    """Example 1: Simple Linear Regression"""
    print("="*60)
    print("Example 1: Simple Linear Regression")
    print("="*60)
    
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([1, 2, 3, 4, 5])
    
    # Fit the model
    model = SimpleLinearRegression()
    model.fit(x, y)
    
    # Print results
    print(f"Model: y = {model.slope:.4f}x + {model.intercept:.4f}")
    print(f"R² Score: {model.score(x, y):.4f}")
    
    # Visualize
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, color="red", marker="o", s=100, label="Actual Data")
    y_pred = model.predict(x)
    plt.plot(x, y_pred, color="blue", linewidth=2, label="Regression Line")
    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title('Simple Linear Regression', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    print()


def example2_housing_prices():
    """Example 2: Housing Price Prediction"""
    print("="*60)
    print("Example 2: Housing Price Prediction")
    print("="*60)
    
    housing_data = np.array([[1800, 3], [2400, 4], [1416, 2], [3000, 5]])
    prices = np.array([350000, 475000, 230000, 640000])
    
    # Fit the model
    model = LinearRegression()
    model.fit(housing_data, prices)
    
    # Print results
    print("Features: [Square Feet, Bedrooms]")
    print(f"Coefficients: {model.coefficients}")
    print(f"Intercept: {model.intercept:.2f}")
    print(f"R² Score: {model.score(housing_data, prices):.4f}")
    
    # Make predictions
    predictions = model.predict(housing_data)
    print("\nPredictions vs Actual:")
    print("-" * 60)
    for i, (sqft, beds) in enumerate(housing_data):
        print(f"House {i+1}: {sqft} sqft, {beds} beds")
        print(f"  Predicted: ${predictions[i]:,.2f}")
        print(f"  Actual:    ${prices[i]:,.2f}")
        print(f"  Error:     ${abs(predictions[i] - prices[i]):,.2f}")
        print()
    print()


def example3_multiple_features():
    """Example 3: Multiple Feature Regression"""
    print("="*60)
    print("Example 3: Multiple Feature Regression")
    print("="*60)
    
    X = np.array([[73, 67, 43], 
                  [91, 88, 64], 
                  [87, 134, 58], 
                  [102, 43, 37], 
                  [69, 96, 70]], dtype='float32')
    
    y = np.array([56, 81, 119, 22, 103], dtype='float32')
    
    # Fit the model
    model = LinearRegression()
    model.fit(X, y)
    
    # Print results
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Coefficients: {model.coefficients}")
    print(f"Intercept: {model.intercept:.4f}")
    print(f"R² Score: {model.score(X, y):.4f}")
    
    # Make predictions
    predictions = model.predict(X)
    print("\nPredictions vs Actual:")
    print("-" * 60)
    for i in range(len(y)):
        print(f"Sample {i+1}: Predicted={predictions[i]:.2f}, Actual={y[i]:.2f}")
    print()


def example4_comparison():
    """Example 4: Compare Simple vs Multiple Linear Regression"""
    print("="*60)
    print("Example 4: Simple vs Multiple Linear Regression")
    print("="*60)
    
    # 1D data
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])
    
    # Simple Linear Regression
    simple_model = SimpleLinearRegression()
    simple_model.fit(x, y)
    simple_pred = simple_model.predict(x)
    simple_r2 = simple_model.score(x, y)
    
    # Multiple Linear Regression
    X = x.reshape(-1, 1)
    multiple_model = LinearRegression()
    multiple_model.fit(X, y)
    multiple_pred = multiple_model.predict(X)
    multiple_r2 = multiple_model.score(X, y)
    
    print("Simple Linear Regression:")
    print(f"  Equation: y = {simple_model.slope:.4f}x + {simple_model.intercept:.4f}")
    print(f"  R² Score: {simple_r2:.6f}")
    
    print("\nMultiple Linear Regression:")
    print(f"  Coefficient: {multiple_model.coefficients[0]:.4f}")
    print(f"  Intercept: {multiple_model.intercept:.4f}")
    print(f"  R² Score: {multiple_r2:.6f}")
    
    print("\nDifference in predictions:", np.max(np.abs(simple_pred - multiple_pred)))
    print("(Should be approximately zero)")
    print()


def example5_visualization_comparison():
    """Example 5: Visualize both models side by side"""
    print("="*60)
    print("Example 5: Visualization Comparison")
    print("="*60)
    
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    y = 2.5 * x + 3 + np.random.normal(0, 2, size=x.shape)
    
    # Fit both models
    simple_model = SimpleLinearRegression()
    simple_model.fit(x, y)
    
    X = x.reshape(-1, 1)
    multiple_model = LinearRegression()
    multiple_model.fit(X, y)
    
    # Plot
    plt.figure(figsize=(15, 5))
    
    # Simple Linear Regression
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, color="red", s=100, alpha=0.6, label="Data")
    plt.plot(x, simple_model.predict(x), color="blue", linewidth=2, label="Fit")
    plt.title(f"Simple Linear Regression\nR²={simple_model.score(x, y):.4f}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Multiple Linear Regression
    plt.subplot(1, 2, 2)
    plt.scatter(x, y, color="red", s=100, alpha=0.6, label="Data")
    plt.plot(x, multiple_model.predict(X), color="green", linewidth=2, label="Fit")
    plt.title(f"Multiple Linear Regression\nR²={multiple_model.score(X, y):.4f}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("Both models should produce identical results for 1D data")
    print()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("LINEAR REGRESSION EXAMPLES")
    print("="*60 + "\n")
    
    # Run all examples
    example1_simple_linear()
    example2_housing_prices()
    example3_multiple_features()
    example4_comparison()
    
    # Uncomment to see visualizations
    # example5_visualization_comparison()
    
    print("="*60)
    print("All examples completed!")
    print("="*60)
