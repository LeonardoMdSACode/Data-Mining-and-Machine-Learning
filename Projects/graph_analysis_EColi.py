import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import requests


# --- Helper: Download Data ---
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
            print(f"Error: The requestr for {url} timed out.")
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}. Error: {e}")
    else:
        print(f"{filename} already exists. Skipping download.")


# --- Part 1: Network Properties (Undirected) ---
def analyze_undirected():
    print("\n--- Part 1: Undirected Network Properties (Ecoli.txt) ---")
    filename = "Ecoli.txt"
    download_file("https://dataminingbook.info/projects/proj_ga/Ecoli.txt", filename)

    # Load Graph
    # The file format is edge list: GeneA GeneB
    G = nx.read_edgelist(filename, create_using=nx.Graph())
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")

    # 1. Diameter (Max shortest path among reachable pairs)
    print("Computing Diameter...")
    max_dist = 0
    # We iterate over all nodes to find all shortest paths
    # Note: nx.shortest_path_length returns a dictionary of targets and distances
    for node in G.nodes():
        lengths = nx.shortest_path_length(G, source=node)
        # lengths includes the distance to itself (0) and reachable nodes
        current_max = max(lengths.values())
        max_dist = max(max_dist, current_max)

    print(f"Diameter (max shortest path in reachable pairs): {max_dist}")

    # 2. Degree Distribution & Power Law Fit
    print("Computing Degree Distribution...")
    degrees = [d for n, d in G.degree()]

    # Calculate P(k)
    degree_counts = {}
    for k in degrees:
        degree_counts[k] = degree_counts.get(k, 0) + 1

    total_nodes = G.number_of_nodes()
    k_values = sorted(degree_counts.keys())
    p_k_values = [degree_counts[k] / total_nodes for k in k_values]

    # Linear Regression (Log-Log)
    # Filter data: Omit first few (small k) and last few (tail) if noisy
    # Heuristic: Keep middle 80% of sorted unique degrees or k > 1
    k_log = np.log10(k_values)
    p_k_log = np.log10(p_k_values)

    # We select a range for the fit (omitting k=1 often helps power laws)
    start_idx = 1 if len(k_values) > 5 else 0
    end_idx = -1  # Include up to the end, or trim if tail is messy

    slope, intercept, r_value, p_value, std_err = linregress(
        k_log[start_idx:end_idx], p_k_log[start_idx:end_idx]
    )
    gamma = -slope
    print(f"Power-law exponent (gamma): {gamma:.4f}")

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.loglog(k_values, p_k_values, "bo", label="Data")

    # Generate best fit line points
    fit_y = 10 ** (intercept + slope * k_log)
    plt.loglog(k_values, fit_y, "r-", label=rf"Fit: $P(k) \propto k^{{-{gamma:.2f}}}$")

    plt.xlabel("Degree k")
    plt.ylabel("Probability P(k)")
    plt.title("Degree Distribution Log-Log Plot")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()

    # 3. Clustering Coefficient
    print("Computing Clustering Coefficient...")
    total_clustering = 0
    nodes_list = list(G.nodes())

    for node in nodes_list:
        neighbors = list(G.neighbors(node))
        k = len(neighbors)

        if k < 2:
            cc = 0
        else:
            links_between_neighbors = 0
            # Check all pairs of neighbors
            for i in range(k):
                for j in range(i + 1, k):
                    if G.has_edge(neighbors[i], neighbors[j]):
                        links_between_neighbors += 1

            # Formula: 2 * E / (k * (k-1))
            cc = (2.0 * links_between_neighbors) / (k * (k - 1))

        total_clustering += cc

    avg_clustering = total_clustering / total_nodes
    print(f"Average Clustering Coefficient: {avg_clustering:.6f}")


# --- Part 2: PageRank (Directed) ---
def analyze_directed():
    print("\n--- Part 2: PageRank in E. Coli (Ecoli-directed.txt) ---")
    filename = "Ecoli-directed.txt"
    download_file(
        "https://dataminingbook.info/projects/proj_ga/Ecoli-directed.txt", filename
    )

    # Create directed graph
    G = nx.read_edgelist(filename, create_using=nx.DiGraph())
    nodes = list(G.nodes())
    N = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    # Build Matrix M implicitly or explicitly.
    # M = 0.9 * A_norm + 0.1 * (1/N) * J
    # To save memory and time, we often use sparse matrix multiplication logic.
    # However, for N ~ 1500, a dense matrix is manageable if needed, but sparse is safer.

    # Construct Transition Matrix (Column Stochastic)
    # M_ij is probability of going j -> i.
    # Note: The problem defines M such that x_i = M x_{i-1}.
    # Usually this implies M is column stochastic (columns sum to 1).

    adj = np.zeros((N, N))

    for u in nodes:
        u_idx = node_to_idx[u]
        out_edges = list(G.neighbors(u))  # u -> v
        degree = len(out_edges)

        if degree > 0:
            weight = 1.0 / degree
            for v in out_edges:
                v_idx = node_to_idx[v]
                adj[v_idx, u_idx] = weight  # Column u has entries
        else:
            # Dangling node (sink): usually distributes to all
            # The prompt implies: 0.1 random link, 0.9 existing.
            # If no existing link, the surfer MUST choose a random link (prob 1.0).
            # Standard PageRank handling replaces zero-columns with 1/N.
            adj[:, u_idx] = 1.0 / N

    # Probability constants
    d = 0.1  # Random jump probability (reset)
    alpha = 1.0 - d  # Follow link probability (0.9)

    # The actual Google Matrix M:
    # M = alpha * adj + d * (1/N * J)
    # We can implement the multiplication v_new = M * v_old without forming dense M

    # Initialization
    x = np.ones(N)  # Starting vector of all 1s

    max_iter = 1000
    threshold = 0.001

    print("Starting Power Iteration...")

    eigenvalue = 0

    for iteration in range(max_iter):
        x_prev = x.copy()

        # Compute M * x_prev
        # Contribution from connected links
        x_new = alpha * np.dot(adj, x_prev)

        # Contribution from random jumps (teleportation)
        # Each node contributes (d * 1/N * sum(x_prev)) to every other node
        sum_x = np.sum(x_prev)
        teleport_contrib = (d / N) * sum_x
        x_new += teleport_contrib

        # Find element with max absolute value
        max_abs_idx = np.argmax(np.abs(x_new))
        max_val = x_new[max_abs_idx]

        # Rescale
        x_scaled = x_new / max_val

        # Check convergence: ||x_i - x_{i-1}||
        diff = np.linalg.norm(x_scaled - x_prev)

        x = x_scaled

        # The scaling factor 'max_val' approximates the eigenvalue
        eigenvalue = max_val

        if diff < threshold:
            print(f"Converged at iteration {iteration+1}")
            break
    else:
        print("It didn't converge.")

    # Final Normalization (Unit Length)
    norm = np.linalg.norm(x)
    x_final = x / norm

    print(f"Dominant Eigenvalue: {eigenvalue:.6f}")

    # Get Top 10 Genes
    # Pair indices with values
    scores = list(enumerate(x_final))
    # Sort by score descending
    scores.sort(key=lambda item: item[1], reverse=True)

    print("\nTop 10 Genes by PageRank:")
    print(f"{'Rank':<5} {'Gene':<15} {'Score':<10}")
    print("-" * 35)
    for i in range(10):
        idx, score = scores[i]
        gene_name = nodes[idx]
        print(f"{i+1:<5} {gene_name:<15} {score:<10.6f}")


if __name__ == "__main__":
    analyze_undirected()
    analyze_directed()
