import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from .optimizer import optimize_noise_with_uniform_baseline, compare_with_baseline, optimize_noise_cutting_plane

def plot_objective_vs_epsilon(
    W: np.ndarray,
    p: float = 2.0,
    alpha: float = 0.1,
    n: int = 100,
    epsilons: List[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Plot objective value vs epsilon for both optimized and uniform solutions.
    
    Args:
        W: Weight matrix
        p: Exponent for the Lp norm
        alpha: Prior distribution parameter
        n: Data size
        epsilons: List of epsilon values to evaluate
        
    Returns:
        Tuple of (optimized_objectives, baseline_objectives)
    """
    if epsilons is None:
        epsilons = np.linspace(0.1, 1.0, 20)
    
    opt_objectives = []
    baseline_objectives = []
    
    for epsilon in epsilons:
        try:
            b_opt = optimize_noise_with_uniform_baseline(W, p, alpha, epsilon, n)
            opt_obj, baseline_obj = compare_with_baseline(W, b_opt, p, alpha, epsilon, n)
            opt_objectives.append(opt_obj)
            baseline_objectives.append(baseline_obj)
        except Exception as e:
            print(f"Failed at epsilon={epsilon}: {str(e)}")
            continue
    
    plt.figure(figsize=(10, 6))
    plt.plot(epsilons, opt_objectives, 'b-', label='Optimized')
    plt.plot(epsilons, baseline_objectives, 'r--', label='Uniform')
    plt.xlabel('Privacy Budget (ε)')
    plt.ylabel(f'Objective Value (L{p} norm)')
    plt.title('Objective Value vs Privacy Budget')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return np.array(opt_objectives), np.array(baseline_objectives)

def plot_noise_scales(
    b_opt: np.ndarray,
    b_uniform: np.ndarray = None,
    title: str = 'Optimized Noise Scales'
) -> None:
    """
    Plot the optimized noise scales and optionally compare with uniform baseline.
    
    Args:
        b_opt: Optimized noise scales
        b_uniform: Uniform noise scale (optional)
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    plt.plot(b_opt, 'b-', label='Optimized')
    if b_uniform is not None:
        uniform_value = b_uniform[0] if isinstance(b_uniform, np.ndarray) else b_uniform
        plt.axhline(y=uniform_value, color='r', linestyle='--', label='Uniform')
    plt.xlabel('Query Index')
    plt.ylabel('Noise Scale')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_constraint_violations(
    W: np.ndarray,
    b: np.ndarray,
    alpha: float,
    epsilon: float,
    n: int
) -> None:
    """
    Plot constraint violations for all (j1, j2) pairs.
    
    Args:
        W: Weight matrix
        b: Noise scales
        alpha: Prior distribution parameter
        epsilon: Privacy budget
        n: Data size
    """
    m, k = W.shape
    violations = np.zeros((k, k))
    
    for j1 in range(k):
        for j2 in range(k):
            if j1 != j2:
                from .utils import compute_constraint_value
                value = compute_constraint_value(W, b, alpha, n, j1, j2)
                violations[j1, j2] = value - np.exp(epsilon)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(violations, cmap='RdBu')
    plt.colorbar(label='Constraint Violation')
    plt.xlabel('j2')
    plt.ylabel('j1')
    plt.title('Constraint Violations for (j1, j2) Pairs')
    plt.show() 