import os
import numpy as np
import requests


class DualSVM:
    """
    SVM implementation using the Dual Formulation and Stochastic Gradient Ascent.
    """

    def __init__(self, kernel_type="linear", C=10.0, epsilon=0.0001, eta=0.001):
        self.kernel_type = kernel_type
        self.C = C
        self.epsilon = epsilon
        self.eta = eta
        self.alpha = None
        self.X = None
        self.y = None

    def _kernel(self, x1, x2):
        dot_product = np.dot(x1, x2)
        if self.kernel_type == "linear":
            return dot_product
        if self.kernel_type == "inhomogeneous_quadratic":
            return (1 + dot_product) ** 2
        if self.kernel_type == "homogeneous_quadratic":
            return dot_product**2
        raise ValueError("Unsupported kernel type.")

    def _compute_kernel_matrix(self, X):
        n_samples = X.shape[0]
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self._kernel(X[i], X[j])
        return K

    def fit(self, X, y):
        self.X = X
        self.y = y
        n_samples = X.shape[0]
        self.alpha = np.zeros(n_samples)

        K = self._compute_kernel_matrix(X)

        iteration = 0
        while True:
            alpha_old = np.copy(self.alpha)
            # Stochastic Gradient Ascent (Algorithm 21.1)
            indices = np.random.permutation(n_samples)
            for k in indices:
                # Gradient of the dual objective w.r.t alpha_k
                gradient = 1 - y[k] * np.sum(self.alpha * y * K[:, k])

                # Update alpha_k
                self.alpha[k] += self.eta * gradient

                # Project onto constraints [0, C]
                if self.alpha[k] < 0:
                    self.alpha[k] = 0
                elif self.alpha[k] > self.C:
                    self.alpha[k] = self.C

            # Convergence check
            if np.linalg.norm(self.alpha - alpha_old) < self.epsilon:
                break

            iteration += 1
            if iteration > 10000:  # Safety break
                break

    def get_support_vectors(self):
        # Indices where alpha_i > 0 (using a small threshold for numerical stability)
        sv_indices = np.where(self.alpha > 1e-6)[0]
        return sv_indices, self.alpha[sv_indices]


def download_data(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        response = requests.get(url, timeout=7)
        with open(filename, "wb") as f:
            f.write(response.content)


def load_data(filename):
    """
    Loads dataset, automatically detecting if the delimiter is a comma or whitespace.
    """
    try:
        # Try loading with comma first
        return _parse_file(filename, delimiter=",")
    except ValueError:
        # Fallback to whitespace delimiter
        return _parse_file(filename, delimiter=None)


def _parse_file(filename, delimiter):
    data = np.loadtxt(filename, delimiter=delimiter)
    X = data[:, :-1]
    y = data[:, -1]
    return X, y


if __name__ == "__main__":
    base_url = "https://dataminingbook.info/data/"
    datasets = ["iris-slwc.txt", "iris-PC.txt"]

    for ds in datasets:
        download_data(base_url + ds, ds)

    C_VAL = 10
    EPS = 0.0001

    # 1. Process iris-slwc.txt
    target_1 = "iris-slwc.txt"
    X1, y1 = load_data(target_1)
    print(f"--- Results for {target_1} ---")

    for k_type in ["linear", "inhomogeneous_quadratic", "homogeneous_quadratic"]:
        print(f"\nKernel: {k_type}")
        model = DualSVM(kernel_type=k_type, C=C_VAL, epsilon=EPS)
        model.fit(X1, y1)
        indices, alphas = model.get_support_vectors()
        for idx, a in zip(indices, alphas):
            print(f"{idx}, {a:.4f}")
        print(f"Number of support vectors: {len(indices)}")

    # 2. Process iris-PC.txt
    target_2 = "iris-PC.txt"
    print(f"\n--- Results for {target_2} ---")
    X2, y2 = load_data(target_2)

    # Per instructions, testing inhomogeneous quadratic kernel here
    model_pc = DualSVM(kernel_type="inhomogeneous_quadratic", C=C_VAL, epsilon=EPS)
    model_pc.fit(X2, y2)
    indices_pc, alphas_pc = model_pc.get_support_vectors()

    for idx, a in zip(indices_pc, alphas_pc):
        print(f"{idx}, {a:.4f}")
    print(f"Number of support vectors: {len(indices_pc)}")
