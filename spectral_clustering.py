'''
The image displays a handwritten quiz regarding graph theory and spectral clustering.
It features a weighted undirected graph $G$ with five vertices
'''

import numpy as np

# 1. Define the Adjacency Matrix (A) based on the graph weights
# Nodes: x1=0, x2=1, x3=2, x4=3, x5=4
A = np.array([
    [0, 5, 7, 0, 0],
    [5, 0, 1, 0, 0],
    [7, 1, 0, 2, 0],
    [0, 0, 2, 0, 10],
    [0, 0, 0, 10, 0]
], dtype=float)

# 2. Calculate Degree Matrix (Delta)
degrees = np.sum(A, axis=1)
Delta = np.diag(degrees)

# 3. Calculate Laplacian Matrix (L)
L = Delta - A

# 4. Eigenvalue Decomposition
# np.linalg.eigh is used for symmetric matrices (more stable)
eigenvalues, eigenvectors = np.linalg.eigh(L)

# Sort eigenvalues and eigenvectors in ascending order
idx = eigenvalues.argsort()
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# 5. Spectral Clustering for k=2
# We use the Fiedler Vector (2nd smallest eigenvalue, index 1)
fiedler_vector = eigenvectors[:, 1]

# Assign clusters based on sign
cluster_1 = [f"x{i+1}" for i, val in enumerate(fiedler_vector) if val < 0]
cluster_2 = [f"x{i+1}" for i, val in enumerate(fiedler_vector) if val >= 0]

# 6. Calculate Ratio Cut
# cut(C1, C2) is the sum of weights between the two sets
cut_val = 0
for i in range(len(A)):
    for j in range(i + 1, len(A)):
        node_i = f"x{i+1}"
        node_j = f"x{j+1}"
        # Check if nodes are in different clusters
        if (node_i in cluster_1 and node_j in cluster_2) or \
           (node_i in cluster_2 and node_j in cluster_1):
            cut_val += A[i, j]

ratio_cut = (cut_val / len(cluster_1)) + (cut_val / len(cluster_2))

# --- Output ---
print("Laplacian Matrix (L):")
print(L)
print("\nEigenvalues (Ascending):")
print(eigenvalues)
print("\nFiedler Vector (u4 in quiz):")
print(fiedler_vector)
print(f"\nCluster 1: {cluster_1}")
print(f"Cluster 2: {cluster_2}")
print(f"Ratio Cut Value: {ratio_cut:.4f}")
