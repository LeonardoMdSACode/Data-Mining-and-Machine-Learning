import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Check if magic04.data exists in the current directory
files = os.listdir('.')

target_file = 'magic04.data'
if target_file in files:
    print(f"{target_file} found.")
else:
    print(f"{target_file} not found.")
    sys.exit()

# Load data and ignore the last column (class label)
columns = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]
df = pd.read_csv(target_file, names=columns)
data = df.iloc[:, :10].values  # Shape (n, d) where n=19020, d=10

n, d = data.shape

# 1. Compute the multivariate mean vector
mu = np.mean(data, axis=0)
print(f"Multivariate Mean Vector:\n{mu}\n")

# Center the data matrix
# Z = X - 1 * mu^T
Z = data - mu

# 2. Sample covariance matrix (Inner products between columns of centered data)
# Formula: (1/n) * (Z^T * Z)
cov_inner = (1/n) * np.dot(Z.T, Z)

# 3. Sample covariance matrix (Outer product between centered data points)
# Formula: (1/n) * sum_{i=1}^n (zi * zi^T)
cov_outer = np.zeros((d, d))
for i in range(n):
    row = Z[i, :].reshape(d, 1)
    cov_outer += np.dot(row, row.T)
cov_outer /= n

print(f"Covariance matrices match: {np.allclose(cov_inner, cov_outer)}\n")

# 4. Correlation between Attribute 1 and 2 (fLength and fWidth)
# Cosine of the angle between centered attribute vectors
attr1_centered = Z[:, 0]
attr2_centered = Z[:, 1]

# Apply the formula: dot product / (norm1 * norm2)
cosine_sim = np.dot(attr1_centered, attr2_centered) / (np.linalg.norm(attr1_centered) * np.linalg.norm(attr2_centered))
print(f"Correlation (Cosine Similarity) between Attr 1 and 2: {cosine_sim:.4f}\n")

# Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(data[:, 0], data[:, 1], alpha=0.1, s=1)
plt.title("Scatter Plot: fLength vs fWidth")
plt.xlabel("fLength (Attr 1)")
plt.ylabel("fWidth (Attr 2)")
plt.grid(True)
plt.show()

# 5. Probability Density Function (PDF) for Attribute 1
plt.figure(figsize=(8, 5))
mu1, std1 = mu[0], np.sqrt(cov_inner[0, 0])
x = np.linspace(mu1 - 4*std1, mu1 + 4*std1, 100)
plt.plot(x, norm.pdf(x, mu1, std1), 'r-', lw=2)
plt.hist(data[:, 0], bins=50, density=True, alpha=0.6, color='g')
plt.title("Normal Distribution PDF vs Histogram: fLength")
plt.xlabel("Value")
plt.ylabel("Density")
plt.show()

# 6. Largest and Smallest Variance
variances = np.diag(cov_inner)
max_var_idx = np.argmax(variances)
min_var_idx = np.argmin(variances)

print(f"Largest Variance: Attr {max_var_idx} ({variances[max_var_idx]:.4f})")
print(f"Smallest Variance: Attr {min_var_idx} ({variances[min_var_idx]:.4f})\n")

# 7. Largest and Smallest Covariance (Off-diagonal elements)
# We mask the diagonal to find covariance between distinct pairs
off_diag_mask = ~np.eye(d, dtype=bool)
off_diag_cov = cov_inner[off_diag_mask]

max_cov = np.max(off_diag_cov)
min_cov = np.min(off_diag_cov)

# Find indices
max_idx = np.unravel_index(np.argmax(cov_inner * off_diag_mask), cov_inner.shape)
min_idx = np.unravel_index(np.argmin(cov_inner * off_diag_mask), cov_inner.shape)

print(f"Largest Covariance: Pair (Attr {max_idx[0]}, Attr {max_idx[1]}) -> {max_cov:.4f}")
print(f"Smallest Covariance: Pair (Attr {min_idx[0]}, Attr {min_idx[1]}) -> {min_cov:.4f}")
