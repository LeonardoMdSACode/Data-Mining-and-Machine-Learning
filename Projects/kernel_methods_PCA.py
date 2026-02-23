import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()  # Raises exception for 4xx/5xx errors

            with open(filename, "wb") as f:
                f.write(response.content)
            print("Download complete.")
        except requests.exceptions.Timeout:
            print(f"Error: The request for {url} timed out.")
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}. Error: {e}")
    else:
        print(f"{filename} already exists. Skipping download.")


# 1. Data Acquisition
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
FILE_NAME = "iris.data"

download_file(DATA_URL, FILE_NAME)

# Load data from local file
raw_data = pd.read_csv(FILE_NAME, header=None)
X = raw_data.iloc[:, :4].values
n = X.shape[0]  # Remember shape returns a tuple: (row, column)

# 2. Kernel Feature Space (Input Space Approach)
# Homogeneous quadratic kernel: K(xi, xj) = (xi . xj)^2
K_raw = (X @ X.T) ** 2

# Centering the kernel matrix
# K_c = (I - 1/n * 11^T) K (I - 1/n * 11^T)
ones = np.ones((n, n)) / n
K_centered = K_raw - ones @ K_raw - K_raw @ ones + ones @ K_raw @ ones

# Normalizing the kernel matrix
# K_norm(i, j) = K_c(i, j) / sqrt(K_c(i, i) * K_c(j, j))
diag = np.diag(K_centered)
# Ensure no division by zero; use small epsilon if necessary
K_normalized = K_centered / np.sqrt(np.outer(diag, diag))


# 3. Explicit Feature Mapping
# For homogeneous quadratic kernel (x.y)^2, mapping phi(x) = all x_a * x_b terms
def phi_map(x):
    # Generates all terms xi * xj for a 4D vector
    return np.outer(x, x).flatten()


Phi = np.array([phi_map(xi) for xi in X])
# Center explicit points
Phi_centered = Phi - np.mean(Phi, axis=0)
# Normalize explicit points (row-wise to unit length in feature space)
Phi_norm_factors = np.linalg.norm(Phi_centered, axis=1)
Phi_normalized = Phi_centered / Phi_norm_factors[:, np.newaxis]

# Consistency Check
K_explicit = Phi_normalized @ Phi_normalized.T
diff_sum = np.sum(np.abs(K_normalized - K_explicit))
print(f"Matrix difference sum: {diff_sum:.2e}")

# 4. Principal Components of Kernel Matrix
# Eigendecomposition
eigenvalues, eigenvectors = np.linalg.eig(K_normalized)
# Sort eigenvalues and eigenvectors descending
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx].real
eigenvectors = eigenvectors[:, idx].real

# Variance Calculation
explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance_ratio)
components_90 = np.argmax(cumulative_variance >= 0.90) + 1

# 5. Projection and Visualization
# Project original points (rows of K) onto first two PCs
# Note: In Kernel PCA, projection is typically K @ eigenvectors
projection = K_normalized @ eigenvectors[:, :2]

plt.figure(figsize=(10, 6))
plt.scatter(projection[:, 0], projection[:, 1], c='navy', edgecolors='white', alpha=0.8)
plt.title("Iris Dataset: Kernel PCA Projection (Homogeneous Quadratic)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True, alpha=0.3)
plt.show()

# Final Metrics
print("-" * 30)
print(f"Required components for 90% variance: {components_90}")
print(f"PC1 Range: [{np.min(projection[:, 0]):.4f}, {np.max(projection[:, 0]):.4f}]")
print(f"PC2 Range: [{np.min(projection[:, 1]):.4f}, {np.max(projection[:, 1]):.4f}]")
print("-" * 30)
