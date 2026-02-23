import os
import urllib.request
import numpy as np
import pandas as pd


class EMClustering:
    def __init__(self, k=3, epsilon=0.001, max_iter=100):
        self.k = k
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.means = None
        self.covs = None
        self.priors = None
        self.iterations = 0
        self.final_responsibilities = None

    def _multivariate_gaussian(self, x, mean, cov):
        d = len(mean)
        safe_cov = cov + np.eye(d) * 1e-6
        det = np.linalg.det(safe_cov)
        inv = np.linalg.inv(safe_cov)

        norm_coeff = 1.0 / (np.power((2 * np.pi), d / 2.0) * np.sqrt(det))
        diff = x - mean
        exponent = -0.5 * np.dot(np.dot(diff, inv), diff.T)
        return norm_coeff * np.exp(exponent)

    def _calculate_responsibilities(self, X, n):
        resp = np.zeros((n, self.k))
        for j in range(n):
            for i in range(self.k):
                resp[j, i] = self.priors[i] * self._multivariate_gaussian(
                    X[j], self.means[i], self.covs[i]
                )
            sum_resp = resp[j, :].sum()
            if sum_resp > 0:
                resp[j, :] /= sum_resp
        return resp

    def _update_parameters(self, X, resp, n):
        nk_soft = resp.sum(axis=0)
        for i in range(self.k):
            if nk_soft[i] > 0:
                self.priors[i] = nk_soft[i] / n
                self.means[i] = np.sum(resp[:, i, np.newaxis] * X, axis=0) / nk_soft[i]
                diff = X - self.means[i]
                self.covs[i] = (
                    np.dot((resp[:, i, np.newaxis] * diff).T, diff) / nk_soft[i]
                )

    def fit(self, X):
        n, d = X.shape
        # Requirement-based initialization: first n/k points for cluster 1, etc.
        nk = n // self.k
        self.means = np.array(
            [X[i * nk : (i + 1) * nk].mean(axis=0) for i in range(self.k)]
        )
        self.covs = np.array(
            [np.cov(X[i * nk : (i + 1) * nk], rowvar=False) for i in range(self.k)]
        )
        self.priors = np.array([1 / self.k] * self.k)

        for _ in range(self.max_iter):
            self.iterations += 1
            old_means = self.means.copy()

            # E-Step: Calculate responsibilities
            resp = self._calculate_responsibilities(X, n)

            # M-Step: Update parameters
            self._update_parameters(X, resp, n)

            # Convergence Check: sum of euclidean distances between old and new means
            dist = np.sum(np.linalg.norm(self.means - old_means, axis=1))
            if dist < self.epsilon:
                break

        self.final_responsibilities = resp
        return self

    def get_assignments(self):
        return np.argmax(self.final_responsibilities, axis=1)

    def calculate_purity(self, assignments, true_labels):
        n = len(true_labels)
        total_correct = 0
        for i in range(self.k):
            indices = np.where(assignments == i)[0]
            if len(indices) == 0:
                continue
            labels_in_cluster = true_labels[indices]
            _, counts = np.unique(labels_in_cluster, return_counts=True)
            total_correct += np.max(counts)
        return total_correct / n

    def report_results(self, y):
        assignments = self.get_assignments()
        purity = self.calculate_purity(assignments, y)

        print("--- EM Algorithm Execution Summary ---")
        print(f"Iterations to converge: {self.iterations}")
        print(f"Total Purity Score: {purity:.4f}\n")

        for i in range(self.k):
            cluster_indices = np.where(assignments == i)[0]
            print(f"=== Cluster {i+1} ===")
            print(f"Size: {len(cluster_indices)}")
            print(f"Final Mean:\n{self.means[i]}")
            print(f"Final Covariance Matrix:\n{self.covs[i]}\n")

        print("Final Cluster Assignments (Index: Cluster):")
        print(assignments)


# --- Main Driver ---
if __name__ == "__main__":
    filename = "iris.data"
    if not os.path.exists(filename):
        print("Local iris.data not found. Downloading...")
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
            filename,
        )

    columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    df = pd.read_csv(filename, header=None, names=columns)

    X = df.iloc[:, :4].values
    y = df.iloc[:, 4].values

    # Initialize, Train, and Report
    em_model = EMClustering(k=3, epsilon=0.001)
    em_model.fit(X)
    em_model.report_results(y)
