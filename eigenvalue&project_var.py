'''
Q1: Solving for lambda3. The 3rd eigeinvalue.
Q2: Finding the Projected Variance.
'''

import numpy as np

# Define the covariance matrix Sigma
Sigma = np.array([
    [20, 9, 2.5],
    [9, 19, 3],
    [2.5, 3, 23]
])

# Define the vector a
a = np.array([1, 2, 3])

# 1. Verification of Eigenvalues and Trace
eigenvalues = np.linalg.eigvals(Sigma)
eigenvalues_sorted = np.sort(eigenvalues)[::-1]
trace_val = np.trace(Sigma)

# 2. Verification of Projected Variance
# Unnormalized quadratic form: a.T @ Sigma @ a
projected_variance_raw = a.T @ Sigma @ a

# Normalized variance (along the unit vector direction of a)
norm_a_sq = a.T @ a
projected_variance_normalized = projected_variance_raw / norm_a_sq

print(f"Sorted Eigenvalues: {eigenvalues_sorted}")
print(f"Matrix Trace: {int(trace_val)}")
print(f"Projected Variance (a.T * Sigma * a): {projected_variance_raw}")
print(f"Normalized Projected Variance: {projected_variance_normalized:.4f}")
