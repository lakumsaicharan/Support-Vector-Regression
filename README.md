# 📊 Support Vector Regression (SVR)

A machine learning implementation of Support Vector Regression algorithm using Python and scikit-learn. This project demonstrates how SVR can be used for regression tasks with the power of kernel methods to capture non-linear relationships.

## 📝 Description

Support Vector Regression (SVR) is a powerful regression algorithm that uses the principles of Support Vector Machines (SVM) for regression tasks. Unlike traditional regression models, SVR tries to fit the best line within a threshold value (epsilon-tube), allowing for controlled error tolerance while maintaining model complexity.

## ✨ Key Features

- 🎯 Non-linear regression with kernel tricks
- 🛡️ Robust to outliers with epsilon-insensitive loss
- 📊 Works well with high-dimensional data
- ⚡ Effective with limited training samples
- 🔧 Multiple kernel options (RBF, linear, polynomial)
- 🎓 Based on statistical learning theory
- 💻 Implemented using scikit-learn
- 📈 Feature scaling aware

## 🛠️ Technologies Used

- **Python 3.x** - Programming language
- **scikit-learn** - Machine learning library
- **NumPy** - Numerical computing
- **pandas** - Data manipulation
- **Matplotlib** - Data visualization
- **Jupyter Notebook** - Interactive development

## 📁 Project Structure

```
Support-Vector-Regression/
├── Support Vector Regression    # Jupyter notebook with implementation
├── LICENSE                      # MIT License
└── README.md                    # Project documentation
```

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/lakumsaicharan/Support-Vector-Regression.git
   cd Support-Vector-Regression
   ```

2. **Install required dependencies:**
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```

3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

## 💻 Usage

1. Open the `Support Vector Regression` notebook
2. Run the cells sequentially to:
   - Load and preprocess the dataset
   - Apply feature scaling
   - Train the SVR model
   - Make predictions
   - Visualize the results

### Basic Implementation

```python
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np

# Feature scaling (important for SVR)
sc_X = StandardScaler()
sc_y = StandardScaler()
X_scaled = sc_X.fit_transform(X)
y_scaled = sc_y.fit_transform(y.reshape(-1,1))

# Create and train the model
regressor = SVR(kernel='rbf')
regressor.fit(X_scaled, y_scaled.ravel())

# Make predictions
y_pred = sc_y.inverse_transform(regressor.predict(X_scaled).reshape(-1,1))
```

## 🎯 How SVR Works

### Core Concepts:

1. **Epsilon-Tube:** Creates a margin of tolerance (ε)
2. **Support Vectors:** Data points outside the epsilon-tube
3. **Kernel Trick:** Maps data to higher dimensions
4. **Hyperplane:** Fits the best line within the tube
5. **Margin Maximization:** Optimizes generalization

### The Epsilon-Insensitive Loss:

```
Loss = 0 if |y - f(x)| ≤ ε
Loss = |y - f(x)| - ε otherwise
```

## 🔑 Key Parameters

### Important Hyperparameters:

- **kernel:** Specifies kernel type ('rbf', 'linear', 'poly', 'sigmoid')
- **C:** Regularization parameter (trade-off between error and margin)
- **epsilon:** Width of the epsilon-tube
- **gamma:** Kernel coefficient for 'rbf', 'poly', 'sigmoid'
- **degree:** Degree for polynomial kernel

```python
regressor = SVR(
    kernel='rbf',
    C=1.0,
    epsilon=0.1,
    gamma='scale'
)
```

## 🔍 Kernel Types

### 1. RBF (Radial Basis Function) - Most Common
```python
regressor = SVR(kernel='rbf', gamma=0.1)
```
- Best for non-linear relationships
- Default choice for most problems

### 2. Linear Kernel
```python
regressor = SVR(kernel='linear')
```
- For linearly separable data
- Faster computation

### 3. Polynomial Kernel
```python
regressor = SVR(kernel='poly', degree=3)
```
- For polynomial relationships
- Specify degree parameter

### 4. Sigmoid Kernel
```python
regressor = SVR(kernel='sigmoid')
```
- Similar to neural networks

## 📊 Model Evaluation Metrics

```python
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# R-squared score
r2 = r2_score(y_test, y_pred)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

# Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)

# Root Mean Squared Error
rmse = np.sqrt(mse)
```

## 📈 Advantages

✅ **Robust to outliers** (epsilon-insensitive loss)  
✅ **Works well with high-dimensional data**  
✅ **Effective with small datasets**  
✅ **Handles non-linear relationships** (kernel trick)  
✅ **Provides good generalization**  
✅ **Multiple kernel options** for flexibility  
✅ **Strong theoretical foundation** (VC theory)

## ⚠️ Limitations

❌ **Requires feature scaling** (sensitive to feature ranges)  
❌ **Computationally expensive** for large datasets  
❌ **Difficult to interpret**  
❌ **Hyperparameter tuning required**  
❌ **Not suitable for very large datasets** (O(n²) to O(n³))  
❌ **Sensitive to kernel and parameter choice**

## 🔧 Feature Scaling - Critical!

**SVR is highly sensitive to feature scales**

```python
from sklearn.preprocessing import StandardScaler

# Always scale features for SVR
sc_X = StandardScaler()
sc_y = StandardScaler()

X_train_scaled = sc_X.fit_transform(X_train)
y_train_scaled = sc_y.fit_transform(y_train.reshape(-1,1)).ravel()

# Fit the model on scaled data
regressor.fit(X_train_scaled, y_train_scaled)

# Scale test data and inverse transform predictions
X_test_scaled = sc_X.transform(X_test)
y_pred_scaled = regressor.predict(X_test_scaled)
y_pred = sc_y.inverse_transform(y_pred_scaled.reshape(-1,1))
```

## 🎯 Hyperparameter Tuning

### Grid Search for Optimal Parameters:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'epsilon': [0.01, 0.1, 0.2, 0.5],
    'kernel': ['rbf', 'linear', 'poly']
}

grid_search = GridSearchCV(SVR(), param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train_scaled, y_train_scaled)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_}")
```

## 📚 Learning Objectives

This project demonstrates:

- ✅ Understanding Support Vector Regression algorithm
- ✅ Importance of feature scaling in SVR
- ✅ Working with different kernel functions
- ✅ Hyperparameter tuning for optimal performance
- ✅ Comparing SVR with other regression algorithms
- ✅ Handling non-linear regression problems
- ✅ Model evaluation and validation
- ✅ Epsilon-tube concept and support vectors

## 🔍 Visualization

### SVR Predictions:
```python
import matplotlib.pyplot as plt

plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(X, regressor.predict(sc_X.transform(X)), color='blue', label='SVR Prediction')
plt.xlabel('Feature')
plt.ylabel('Target')
plt.title('Support Vector Regression')
plt.legend()
plt.show()
```

### Epsilon-Tube Visualization:
```python
# Plot epsilon-tube
plt.fill_between(X.ravel(), 
                 (y_pred - epsilon).ravel(), 
                 (y_pred + epsilon).ravel(), 
                 alpha=0.2, label='Epsilon-tube')
```

## 🎨 Common Use Cases

- 🏠 **Real Estate:** House price prediction
- 📊 **Finance:** Stock price forecasting
- ⚡ **Energy:** Power consumption prediction
- 🌡️ **Weather:** Temperature forecasting
- 💵 **Economics:** GDP growth prediction
- 💊 **Healthcare:** Disease progression modeling

## 🔄 Comparison with Other Algorithms

| Algorithm | Outlier Robustness | Scalability | Interpretability | Feature Scaling |
|-----------|-------------------|-------------|------------------|----------------|
| SVR | High | Low | Low | Required |
| Linear Regression | Low | High | High | Not Required |
| Decision Tree | Medium | High | High | Not Required |
| Random Forest | High | Medium | Medium | Not Required |
| Polynomial Regression | Low | Medium | Medium | Recommended |

## 💡 Best Practices

1. **Always scale features** before training SVR
2. **Start with RBF kernel** for non-linear problems
3. **Use Grid Search** for hyperparameter tuning
4. **Consider computational cost** for large datasets
5. **Try different C values** (0.1, 1, 10, 100)
6. **Tune epsilon** based on acceptable error tolerance
7. **Compare with simpler models** first

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs or issues
- Suggest new features
- Submit pull requests
- Improve documentation
- Add kernel examples

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Lakum Sai Charan**
- GitHub: [@lakumsaicharan](https://github.com/lakumsaicharan)

## 🌟 Acknowledgments

- scikit-learn documentation and community
- Support Vector Machines research papers
- Machine learning best practices
- #100DaysOfCode community

## 📚 Mathematical Foundation

### SVR Optimization Problem:

**Minimize:**
```
(1/2) ||w||² + C Σ(ξᵢ + ξᵢ*)
```

**Subject to:**
```
yᵢ - wᵀxᵢ - b ≤ ε + ξᵢ
wᵀxᵢ + b - yᵢ ≤ ε + ξᵢ*
ξᵢ, ξᵢ* ≥ 0
```

Where:
- **w:** Weight vector
- **C:** Regularization parameter
- **ε:** Epsilon (tube width)
- **ξ:** Slack variables

## 💡 Next Steps

- 🚀 Try **Nu-SVR** for automatic epsilon selection
- 🎯 Implement **custom kernels** for specific problems
- 📊 Compare with **Gaussian Process Regression**
- 🔍 Add **cross-validation** for robust evaluation
- 📈 Explore **ensemble methods** combining SVR

---

*Part of my Machine Learning journey* 🚀
