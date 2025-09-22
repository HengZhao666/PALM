# Laplace Noise Optimization

This project implements an optimization solver for finding optimal noise scales in a privacy-preserving mechanism. The optimization problem minimizes the sum of noise scales while ensuring differential privacy constraints are satisfied.

## Requirements

- Python 3.8 or later
- Dependencies listed in `requirements.txt`

## Problem Description

The optimization problem minimizes:
\[
\sum_{l=1}^m b_l^p
\]

Subject to privacy constraints:
\[
\max_{j_1, j_2} \frac{1}{\sum_{j \neq j_2} \alpha \exp \left( \frac{1}{n} \sum_{l=1}^m \frac{|w_{lj} - w_{l j_1}|}{b_l} \right) + [1 - (k-1)\alpha] \exp \left( \frac{1}{n} \sum_{l=1}^m \frac{|w_{l j_2} - w_{l j_1}|}{b_l} \right)} \leq \exp(\epsilon)
\]

## Installation

1. Ensure you have Python 3.8 or later installed
2. Clone the repository
3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

**Recommended: Use `optimize_noise_with_uniform_baseline` function**

The `optimize_noise_with_uniform_baseline` function is the recommended approach as it provides better numerical stability and faster convergence compared to the original `optimize_noise` function, which can be unstable and slow.

**Key advantages of `optimize_noise_with_uniform_baseline`:**
- Uses uniform baseline as initial guess for better convergence
- Includes relaxed constraint tolerance for numerical stability
- Implements fallback strategies when optimization fails
- Adds regularization to prevent extreme values
- Provides solution repair mechanisms
- Better handling of ill-conditioned matrices

Basic usage example:
```python
from src.optimizer import optimize_noise_with_uniform_baseline
import numpy as np

# Generate random weight matrix
W = np.random.rand(10, 5)  # 10 queries, 5 classes

# Optimize noise scales (recommended method)
b_opt = optimize_noise_with_uniform_baseline(
    W=W,
    p=2,           # L2 norm
    alpha=0.1,     # Prior distribution parameter
    epsilon=1.0,   # Privacy budget
    n=100          # Data size
)

print("Optimal noise scales:", b_opt)
```

### Alternative (not recommended)

The original `optimize_noise` function is available but not recommended due to stability issues and slower performance:

```python
from src.optimizer import optimize_noise

# Not recommended - may be unstable and slow
b_opt = optimize_noise(W=W, p=2, alpha=0.1, epsilon=1.0, n=100)
```

## Project Structure

- `src/optimizer.py`: Core optimization logic
- `src/utils.py`: Utility functions for numerical stability and validation
- `src/plot.py`: Visualization functions
- `main.py`: Example usage script

## Running Tests

```bash
pytest
```

## Features

- Numerical stability using log-sum-exp trick
- Efficient constraint handling
- Visualization of optimization results

- Validation of privacy constraints
- Baseline comparison with uniform noise 

## Running Experiments in Jupyter Notebook

To run the experimental analysis described in the paper, launch Jupyter in the `laplace_optimization` directory:

```bash
cd laplace_optimization
jupyter notebook
```

Open the provided notebook and follow the instructions to reproduce the experiments on noise scale optimization and the effect of matrix structure and parameter p. 