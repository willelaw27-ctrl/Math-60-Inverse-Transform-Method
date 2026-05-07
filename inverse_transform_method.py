"""
Inverse Transform Method for Exponential Distribution
Demonstrates: u = np.random variable, lambda = 1, T = -1/lambda * ln(u)
"""

import numpy as np
import matplotlib.pyplot as plt

def inverse_transform_exponential(lambda_param, n_samples=10000):
    """
    Generate exponential random variables using the inverse transform method.
    
    Parameters:
    - lambda_param: Rate parameter (lambda = 1 in this case)
    - n_samples: Number of samples to generate
    
    Formula: T = -1/lambda * ln(u)
    where u ~ Uniform(0,1) and T ~ Exponential(lambda)
    """
    # Generate uniform random variables u in (0, 1)
    u = np.random.uniform(0, 1, n_samples)
    
    # Apply inverse transform formula: T = -1/lambda * ln(u)
    T = -1/lambda_param * np.log(u)
    
    return u, T


def theoretical_exponential_pdf(x, lambda_param):
    """
    Theoretical exponential PDF: f(x) = lambda * exp(-lambda * x)
    """
    return lambda_param * np.exp(-lambda_param * x)


def main():
    # Parameters
    lambda_param = 1  # Rate parameter
    n_samples = 10000
    
    print("=" * 60)
    print("Inverse Transform Method - Exponential Distribution")
    print("=" * 60)
    print(f"Parameters: lambda = {lambda_param}, n_samples = {n_samples}")
    print()
    
    # Generate samples using inverse transform method
    u, T = inverse_transform_exponential(lambda_param, n_samples)
    
    # Calculate statistics
    print("Generated Exponential Random Variables Statistics:")
    print(f"Mean: {np.mean(T):.4f} (theoretical: {1/lambda_param:.4f})")
    print(f"Variance: {np.var(T):.4f} (theoretical: {1/lambda_param**2:.4f})")
    print(f"Min: {np.min(T):.4f}, Max: {np.max(T):.4f}")
    print()
    
    # Verify the uniform distribution of u
    print("Generated Uniform Random Variables Statistics:")
    print(f"Mean: {np.mean(u):.4f} (theoretical: 0.5)")
    print(f"Variance: {np.var(u):.4f} (theoretical: {1/12:.4f})")
    print()
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Uniform distribution (u values)
    ax1 = axes[0, 0]
    ax1.hist(u, bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')
    ax1.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Theoretical PDF')
    ax1.set_xlabel('u (Uniform Random Variable)')
    ax1.set_ylabel('Density')
    ax1.set_title('Histogram of Uniform Random Variables (u)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Exponential distribution (T values) - Histogram
    ax2 = axes[0, 1]
    ax2.hist(T, bins=50, density=True, alpha=0.7, color='green', edgecolor='black')
    x_range = np.linspace(0, np.max(T), 1000)
    ax2.plot(x_range, theoretical_exponential_pdf(x_range, lambda_param), 
             'r-', linewidth=2, label='Theoretical PDF')
    ax2.set_xlabel('T (Exponential Random Variable)')
    ax2.set_ylabel('Density')
    ax2.set_title(f'Histogram of Exponential RVs (λ = {lambda_param})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 10)
    
    # Plot 3: Scatter plot of u vs T
    ax3 = axes[1, 0]
    ax3.scatter(u[:1000], T[:1000], alpha=0.5, s=20, color='purple')
    ax3.set_xlabel('u (Uniform RV)')
    ax3.set_ylabel('T (Exponential RV)')
    ax3.set_title('Relationship: T = -1/λ * ln(u)')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Q-Q plot for exponential distribution
    ax4 = axes[1, 1]
    sorted_T = np.sort(T)
    theoretical_quantiles = -np.log(1 - np.arange(1, n_samples+1) / (n_samples+1)) / lambda_param
    ax4.scatter(theoretical_quantiles, sorted_T, alpha=0.5, s=10, color='orange')
    ax4.plot([0, np.max(theoretical_quantiles)], [0, np.max(theoretical_quantiles)], 
             'r--', linewidth=2, label='Perfect Fit')
    ax4.set_xlabel('Theoretical Quantiles')
    ax4.set_ylabel('Sample Quantiles')
    ax4.set_title('Q-Q Plot: Exponential Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('inverse_transform_method.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'inverse_transform_method.png'")
    plt.show()
    
    # Proof verification
    print("\n" + "=" * 60)
    print("PROOF VERIFICATION")
    print("=" * 60)
    print("\nThe Inverse Transform Method proves that:")
    print("If u ~ Uniform(0,1), then T = -1/λ * ln(u) ~ Exponential(λ)")
    print("\nThis is because:")
    print("1. For u ~ Uniform(0,1), we have F_U(u) = u for u ∈ [0,1]")
    print("2. For Exponential(λ): F_T(t) = 1 - e^(-λt) for t ≥ 0")
    print("3. If T = F_T^(-1)(u), then:")
    print("   1 - e^(-λt) = u")
    print("   e^(-λt) = 1 - u")
    print("   -λt = ln(1 - u)")
    print("   t = -1/λ * ln(1 - u)")
    print("\n4. Since u ~ Uniform(0,1), then 1-u also ~ Uniform(0,1)")
    print("   Therefore: T = -1/λ * ln(u) ~ Exponential(λ) ✓")


if __name__ == "__main__":
    main()
