# Machine Learning Specialization

A comprehensive learning resource for the Machine Learning Specialization course, implementing fundamental machine learning algorithms from scratch and exploring key concepts.

## Project Structure

```
MachineLearningSpecialization/
├── week1/                          # Week 1: Linear Regression Fundamentals
│   ├── NotesOnLab1.ipynb          # Interactive Jupyter notebook with hands-on exercises
│   ├── lab_utils_uni.py           # Utility functions for univariate linear regression
│   ├── lab_utils_common.py        # Common utility functions for all labs
│   ├── deeplearning.mplstyle      # Custom matplotlib style for consistent visualizations
│   ├── data.txt                   # Sample dataset for training
│   └── images/                    # Supporting images and visualizations
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

## Week 1: Linear Regression & Gradient Descent

### Overview
This module covers the fundamentals of linear regression, including:

- **Linear Regression Model**: The basic model `f(x) = wx + b` for single-variable predictions
- **Cost Function**: Mean squared error calculation to measure model performance
- **Gradient Descent**: An optimization algorithm to find optimal parameters `w` and `b`
- **Visualization**: Interactive plots to understand how parameters affect predictions

### Key Concepts Implemented

#### 1. Linear Regression Model
```python
def f(x, w, b):
    return [w * x_i + b for x_i in x]
```
Predicts output values based on input features using a linear relationship.

#### 2. Cost Function (Mean Squared Error)
```python
def compute_cost(x, y, w, b):
    m = len(x)
    cost_sum = sum((f(x[i], w, b) - y[i]) ** 2 for i in range(m))
    return cost_sum / (2 * m)
```
Measures the difference between predicted and actual values.

#### 3. Gradient Descent
```python
def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    # Iteratively updates parameters to minimize cost
```
Finds optimal parameters by taking steps in the direction of steepest descent.

#### 4. Gradient Computation
```python
def compute_gradient(x, y, w, b):
    # Calculates partial derivatives (dj_dw, dj_db)
```
Computes the direction of steepest ascent in the cost function.

### Files Description

- **NotesOnLab1.ipynb**: Interactive Jupyter notebook containing:
  - Data loading and exploration
  - Model visualization with various parameter values
  - Cost function analysis
  - Gradient descent implementation and visualization
  - Training examples with different learning rates

- **lab_utils_uni.py**: Utility functions for single-variable linear regression:
  - `plt_intuition()`: Visualizes how cost varies with parameters
  - `plt_stationary()`: Interactive parameter adjustment tool
  - `soup_bowl()`: 3D cost surface visualization
  - `plt_contour_wgrad()`: Contour plot with gradient information
  - `plt_update_onclick()`: Interactive parameter updating
  - `plt_gradients()`: Gradient vector visualization

- **lab_utils_common.py**: Common utilities including:
  - `compute_cost_matrix()`: Vectorized cost computation for multiple features
  - `compute_gradient_matrix()`: Vectorized gradient computation
  - Custom color definitions for consistent styling

- **deeplearning.mplstyle**: Custom matplotlib style for professional-looking plots

### Getting Started

#### Prerequisites
```bash
pip install numpy matplotlib ipywidgets jupyter
```

#### Running the Notebook
```bash
jupyter notebook week1/NotesOnLab1.ipynb
```

### Example Usage

```python
import numpy as np
from lab_utils_uni import plt_intuition

# Training data
x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
y_train = np.array([250, 300, 480, 430, 630, 730])

# Initialize parameters
w_init = 0
b_init = 0

# Set hyperparameters
iterations = 10000
alpha = 1.0e-2

# Run gradient descent
w_final, b_final, J_hist, p_hist = gradient_descent(
    x_train, y_train, w_init, b_init, alpha, iterations, 
    compute_cost, compute_gradient
)

print(f"Final parameters: w={w_final:.4f}, b={b_final:.4f}")
```

### Learning Outcomes

After completing this module, you should understand:

✓ How linear regression models work  
✓ The concept of cost functions and why they matter  
✓ How gradient descent optimizes model parameters  
✓ The relationship between learning rate and convergence  
✓ How to visualize and interpret model behavior  

### Notes

- This is an educational implementation focusing on understanding the algorithms
- The data uses house prices (in 1000s of dollars) vs. size (in 1000 sq ft) as an example
- All implementations use NumPy arrays for efficient computation
- Interactive visualizations are enabled through Jupyter widgets

## Installation & Setup

1. Clone or download this repository
2. Navigate to the project directory
3. Install dependencies: `pip install -r requirements.txt` (if available)
4. Start Jupyter and open the notebooks
5. Run cells sequentially to follow the learning path

## License

Educational material for the Machine Learning Specialization.

---

**Happy Learning!** 🚀
