# PALM: PML-Adaptive Laplace Mechanism

This project implements the **PML-Adaptive Laplace Mechanism (PALM)**, a privacy-preserving mechanism that optimizes noise scales for query workloads under Pufferfish with Maximum Likelihood (PML) privacy constraints. PALM addresses the limitation of standard Laplace mechanisms by applying customized noise scales to different queries based on their individual characteristics, significantly improving the privacy-utility trade-off.

## Requirements

- Python 3.8 or later
- Dependencies listed in `requirements.txt`

## Algorithm Overview

PALM addresses the problem where individual queries in a workload matrix exhibit substantial scale disparities. For example, one query might compute an average while another calculates a total count, yielding outputs differing by a factor of n (database size). The standard Laplace mechanism, which uses uniform noise scales based on global sensitivity, can severely degrade accuracy for queries with lower variability.

### Query Model

PALM considers query release by perturbing outputs with Laplace noise using query-specific scales:

```
Z^m = W^{m×N} · Y^N + N^m,  where N_l ~ Lap(b_l)
```

Where:
- `W^{m×N}` is the query workload matrix (m queries, N classes)
- `Y^N` is the database representation
- `{b_l}` are the customized noise scales for each query l
- Noise components are independent across queries

### Optimization Problem

The algorithm solves the following nonlinear optimization problem:

**Minimize:** `∑(l=1 to m) b_l^p` (expected ℓ_p-norm of noise error)

**Subject to:** PML privacy constraint:
```
max_{j1,j2} [ 1 / (∑_{j≠j2} α·exp(-||w'_{:,j} - w'_{:,j1}||_1 / n) + [1-(N-1)α]·exp(-||w'_{:,j2} - w'_{:,j1}||_1 / n)) ] ≤ exp(ε_total)
```

Where `w'_{:,j} = [w_{1j}/b_1, w_{2j}/b_2, ..., w_{mj}/b_m]^T` is the scaled workload matrix.

### Key Features

- **Query-specific noise scaling**: Each query gets optimized noise based on its sensitivity
- **PML privacy guarantee**: Stronger than differential privacy for certain threat models  
- **Nonlinear optimization**: Uses advanced solvers (SLSQP, trust-constr) for nonconvex constraints
- **Utility optimization**: Minimizes expected noise error while maintaining privacy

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

# Define query workload matrix
# Example: 10 queries over 5 data classes
W = np.random.rand(10, 5)  # Shape: (m queries, N classes)

# Optimize noise scales using PALM
b_opt = optimize_noise_with_uniform_baseline(
    W=W,
    p=2,           # Lp norm for utility measure (p=2 minimizes variance)
    alpha=0.1,     # Prior distribution parameter (α ∈ (0, 1/N])
    epsilon=1.0,   # Total privacy budget (ε_total)
    n=100          # Database size
)

print("Optimal noise scales for each query:", b_opt)

# Apply noise to query results
query_results = W @ database_vector  # True query outputs
noisy_results = query_results + np.array([
    np.random.laplace(0, scale) for scale in b_opt
])
```

### Alternative (not recommended)

The original `optimize_noise` function is available but not recommended due to stability issues and slower performance:

```python
from src.optimizer import optimize_noise

# Not recommended - may be unstable and slow
b_opt = optimize_noise(W=W, p=2, alpha=0.1, epsilon=1.0, n=100)
```

## Project Structure

- `src/optimizer.py`: Core PALM optimization algorithms
  - `optimize_noise_with_uniform_baseline()`: Recommended stable implementation
  - `optimize_noise()`: Original implementation (not recommended)
  - `compare_with_baseline()`: Performance comparison utilities
- `src/utils.py`: Utility functions for constraint validation and baseline computation
  - `compute_constraint_value()`: PML constraint evaluation
  - `validate_solution()`: Solution verification
  - `compute_uniform_baseline()`: Uniform noise baseline calculation
- `src/plot.py`: Visualization functions for optimization results
- `requirements.txt`: Python dependencies

## Running Tests

```bash
pytest
```

## Technical Features

### Algorithm Implementation
- **Nonlinear optimization**: Uses SciPy's SLSQP and trust-constr methods for handling nonconvex PML constraints
- **Multiple solver strategies**: Automatic fallback between optimization methods for robustness
- **Numerical stability**: Log-sum-exp tricks and careful handling of exponential terms
- **Constraint validation**: Rigorous verification of PML privacy bounds

### Optimization Enhancements  
- **Smart initialization**: Uses uniform baseline as starting point for better convergence
- **Constraint relaxation**: Adaptive tolerance adjustment for numerical stability
- **Solution repair**: Automatic scaling when solutions slightly violate constraints
- **Regularization**: Prevents extreme noise scale values

### Utility Functions
- **Baseline comparison**: Compare PALM performance against uniform Laplace mechanism
- **Visualization tools**: Plot optimization results and convergence behavior  
- **Matrix condition checking**: Detect ill-conditioned workload matrices
- **Performance metrics**: Utility improvement quantification 

## Running Experiments in Jupyter Notebook

To run the experimental analysis described in the paper, launch Jupyter in the `laplace_optimization` directory:

```bash
cd laplace_optimization
jupyter notebook
```

Open the provided notebook and follow the instructions to reproduce the experiments on noise scale optimization and the effect of matrix structure and parameter p. 