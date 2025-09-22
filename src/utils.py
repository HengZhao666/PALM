import numpy as np
from typing import Tuple, List

def log_sum_exp(x: np.ndarray) -> float:
    """
    Compute log(sum(exp(x))) in a numerically stable way.
    
    Args:
        x: Input array
        
    Returns:
        log(sum(exp(x)))
    """
    x_max = np.max(x)
    if x_max == -np.inf:
        return -np.inf
    return x_max + np.log(np.sum(np.exp(x - x_max)))

def compute_min_noise_scale(W: np.ndarray, epsilon: float, n: int) -> float:
    """
    Compute the minimum noise scale that satisfies differential privacy constraints.
    
    Given a query workload matrix W and privacy budget epsilon, computes the minimum
    noise scale nb such that: max_{i,j} exp(||wi-wj||_1 / nb) <= exp(epsilon)
    
    This is equivalent to: nb >= max_{i,j} (||wi-wj||_1) / epsilon
    
    Args:
        W: Query workload matrix of shape (m, k), where k is number of histogram bins
        epsilon: Privacy budget
        n: data size
    Returns:
        Minimum noise scale that satisfies the differential privacy constraint
    """
    m, k = W.shape
    max_l1_diff = 0.0
    
    # Compute maximum L1 norm difference between any two columns
    for i in range(k):
        for j in range(k):
            if i != j:
                l1_diff = np.sum(np.abs(W[:, i] - W[:, j]))
                max_l1_diff = max(max_l1_diff, l1_diff)
    
    # Minimum noise scale to satisfy differential privacy
    min_noise_scale = max_l1_diff / (n * epsilon)   # n is the data size  
    
    return min_noise_scale

def compute_weight_differences(W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the negative L1 norm of differences between weight vectors, scaled by noise.
    
    Args:
        W: Weight matrix of shape (m, k)
        b: Noise scales of shape (m,)
        
    Returns:
        Array of shape (k, k) containing negative scaled L1 norms
    """
    m, k = W.shape
    diffs = np.zeros((k, k))
    
    for j1 in range(k):
        for j2 in range(k):
            diffs[j1, j2] = -np.sum(np.abs(W[:, j1] - W[:, j2]) / b)
            
    return diffs

def compute_constraint_value(
    W: np.ndarray,
    b: np.ndarray,
    alpha: float,
    n: int,
    j1: int,
    j2: int
) -> float:
    """
    Compute the constraint value for a specific (j1, j2) pair.
    
    Args:
        W: Weight matrix
        b: Noise scales
        alpha: Prior distribution parameter
        n: Data size
        j1, j2: Class indices
        
    Returns:
        Constraint value (should be <= exp(epsilon))
    """
    m, k = W.shape

    # Vectorized computation for fixed j1 across all j
    diff = np.abs(W - W[:, j1][:, None]) / b[:, None]  # (m, k)
    neg_scaled_l1 = -np.sum(diff, axis=0)              # (k,)

    # Build log terms for all j, set special mass at j2
    log_terms = np.log(alpha) + neg_scaled_l1 / n
    log_terms[j2] = np.log(1 - (k - 1) * alpha) + neg_scaled_l1[j2] / n

    log_sum = log_sum_exp(log_terms)
    return np.exp(-log_sum)

def validate_solution(
    W: np.ndarray,
    b: np.ndarray,
    alpha: float,
    epsilon: float,
    n: int,
    tol: float = 1e-6  # Add tolerance parameter
) -> Tuple[bool, float]:
    """
    Validate if the solution satisfies all constraints.
    
    Args:
        W: Weight matrix
        b: Optimized noise scales
        alpha: Prior distribution parameter
        epsilon: Privacy budget
        n: Data size
        tol: Tolerance for constraint violation (default: 1e-6)
        
    Returns:
        Tuple of (is_valid, max_violation)
    """
    m, k = W.shape
    max_value = -np.inf

    log_alpha = np.log(alpha)
    log_mass_special = np.log(1 - (k - 1) * alpha)

    for j1 in range(k):
        # Precompute per (j1, j) terms once
        diff = np.abs(W - W[:, j1][:, None]) / b[:, None]  # (m, k)
        neg_scaled_l1 = -np.sum(diff, axis=0)              # (k,)
        base = neg_scaled_l1 / n

        for j2 in range(k):
            if j1 == j2:
                continue
            log_terms = log_alpha + base
            # ensure we don't mutate shared array
            lt = log_terms.copy()
            lt[j2] = log_mass_special + base[j2]
            value = np.exp(-log_sum_exp(lt))
            if value > max_value:
                max_value = value

    # Add tolerance to the comparison
    return max_value <= np.exp(epsilon) + tol, max_value

def compute_uniform_baseline(
    W: np.ndarray,
    alpha: float,
    epsilon: float,
    n: int
) -> float:
    """
    Compute the uniform noise baseline (all b_l equal).
    
    Args:
        W: Weight matrix
        alpha: Prior distribution parameter
        epsilon: Privacy budget
        n: Data size
        
    Returns:
        Uniform noise scale that satisfies constraints
    """
    m, k = W.shape
    
    def objective(b):
        return b
    
    def constraint(b):
        # Use the same b for all dimensions
        b_vec = np.ones(m) * b
        is_valid, max_value = validate_solution(W, b_vec, alpha, epsilon, n)
        return  np.exp(epsilon)-max_value
    
    # Start with a reasonable guess based on the maximum weight difference
    max_diff = np.max(np.abs(W[:, :, None] - W[:, None, :]))
    b0 = np.sum(max_diff) / (n * epsilon)  # Initial guess based on privacy budget
    
    # Use scipy's minimize to find the minimum uniform b
    from scipy.optimize import minimize
    result = minimize(
        objective,
        b0,
        constraints={'type': 'ineq', 'fun': constraint},
        bounds=[(1e-6, None)],
        method='SLSQP',
        options={'ftol': 1e-8}
    )
    
    return result.x[0] 