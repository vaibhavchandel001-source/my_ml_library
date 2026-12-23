# MyML — A Machine Learning Library from Scratch

A miniature machine learning library built using Python and NumPy, inspired by the design and functionality of Scikit-learn.

The purpose of this project is to understand the mathematical foundations and internal implementation of machine learning algorithms rather than simply using existing libraries.

## Features

### Regression
- Linear Regression
- Polynomial Regression
- Ridge Regression

### Classification
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

### Unsupervised Learning
- K-Means Clustering
- Principal Component Analysis (PCA)

### Preprocessing
- Standard Scaling
- Polynomial Features

### Model Selection
- Train-Test Split
- K-Fold Cross-Validation

## Technologies

- Python
- NumPy
- Scikit-learn (used for reference comparisons and experiments)
- Pytest (testing)

## Installation

Clone the repository:

```bash
git clone https://github.com/vaibhavchandel001-source/my_ml_library.git
cd my_ml_library
```

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Example: Linear Regression

```python
from myml.linear_model import LinearRegression
import numpy as np

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

model = LinearRegression(
    learning_rate=0.01,
    iteration=1000
)

model.fit(X, y)

predictions = model.predict(X)

print(predictions)
```

See the `experiments/` directory for additional examples and comparisons.

## Testing

Run the test suite from the project root:

```bash
python -m pytest
```

## Project Structure

```text
my_ml_library/
├── myml/
│   ├── linear_model/
│   ├── neighbors/
│   ├── tree/
│   ├── cluster/
│   ├── decomposition/
│   ├── preprocessing/
│   └── model_selection/
├── tests/
├── experiments/
├── docs/
├── README.md
└── requirements.txt
```

## Limitations

This is an educational project, not a production replacement for Scikit-learn.

The implementations focus on understanding core algorithms and may not include all optimizations, advanced options, or edge-case handling found in mature ML libraries.

## Project Goal

Build a machine learning library from scratch while developing a deeper understanding of:

- Linear algebra
- Calculus and gradient descent
- Probability and statistics
- Optimization
- Classical machine learning algorithms