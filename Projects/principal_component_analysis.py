import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def power_iteration(Sigma, epsilon=1e-4, max_iter=1000):
    d = Sigma.shape[0]
    # Initialize x0 as vector of ones
    x_prev = np.ones((d, 1))

    for _ in range(max_iter):
        x_i = Sigma @ x_prev

        # Find max absolute value for scaling
        m = np.argmax(np.abs(x_i))
        x_im = x_i[m, 0]
        x_prev_m = x_prev[m, 0]

        # Scale to avoid numerical issues
        x_i_scaled = x_i / x_im

        # Check convergence
        if np.linalg.norm(x_i_scaled - x_prev) < epsilon:
            # Final eigenvalue calculation
            eigenvalue = x_im / x_prev_m
            # Normalize to unit length
            eigenvector = x_i_scaled / np.linalg.norm(x_i_scaled)
            return eigenvalue, eigenvector

        x_prev = x_i_scaled
    return None, None


def two_pc_iteration(Sigma, epsilon=1e-3, max_iter=1000):
    d = Sigma.shape[0]
    # Initialize X0 (d x 2) with unit length columns
    X_prev = np.random.rand(d, 2)
    X_prev[:, 0] /= np.linalg.norm(X_prev[:, 0])
    X_prev[:, 1] /= np.linalg.norm(X_prev[:, 1])

    for _ in range(max_iter):
        X_curr = Sigma @ X_prev

        a = X_curr[:, 0:1]
        b = X_curr[:, 1:2]

        # Orthogonalize b with respect to a
        b = b - ((b.T @ a) / (a.T @ a)) * a

        # Update X_curr with orthogonalized b
        X_curr_ortho = np.hstack((a, b))

        # Normalize columns to unit length
        X_curr_norm = X_curr_ortho / np.linalg.norm(X_curr_ortho, axis=0)

        # Convergence check: total absolute difference
        if np.sum(np.abs(X_curr_norm - X_prev)) < epsilon:
            return X_curr_norm

        X_prev = X_curr_norm
    return X_prev


def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()

            with open(filename, "wb") as f:
                f.write(response.content)
            print("Download complete.")
        except requests.exceptions.Timeout:
            print(f"Error: The request for {url} timed out.")
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}. Error: {e}")
    else:
        print(f"{filename} already exists. Skipping download.")


# 1. Load Data
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"
FILE_NAME = "magic04.data"

download_file(DATA_URL, FILE_NAME)

columns = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]
df = pd.read_csv(FILE_NAME, names=columns)

# Ignore categorical class label
data = df.iloc[:, :10].values  # Shape (n, d) where n=19020, d=10

# 2. Compute Covariance Matrix Sigma
# Center the data first (standard requirement for PCA)
data_centered = data - np.mean(data, axis=0)
Sigma = np.cov(data_centered, rowvar=False)

# 3. Task: Dominant Eigenvalue/vector
val1, vec1 = power_iteration(Sigma)
print(f"Dominant Eigenvalue: {val1:.4f}")

# 4. Task: First Two Principal Components
U = two_pc_iteration(Sigma)
u1, u2 = U[:, 0], U[:, 1]

# 5. Project original points onto the two PCs
# Projection: Y = X @ U
projected_data = data_centered @ U

# 6. Plotting
plt.figure(figsize=(10, 7))
plt.scatter(projected_data[:, 0], projected_data[:, 1], alpha=0.3, s=2, c='cobalt' if 'cobalt' in plt.colormaps else None)
plt.title("Data Projected onto First Two Principal Components")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
