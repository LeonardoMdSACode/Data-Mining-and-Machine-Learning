import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict


class DenclueClustering:
    def __init__(self, h=0.3, eps=0.0001):
        self.h = h
        self.eps = eps
        self.data = None
        self.labels_true = None

    def load_data(self, filename="iris.data"):
        if os.path.exists(filename):
            df = pd.read_csv(filename, header=None)
        else:
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
            df = pd.read_csv(url, header=None)
            df.to_csv(filename, index=False, header=False)

        raw_X = df.iloc[:, :-1].values
        self.labels_true = df.iloc[:, -1].values
        # Min-Max Scaling is mandatory for predictable h and xi behavior
        self.data = (raw_X - raw_X.min(axis=0)) / (
            raw_X.max(axis=0) - raw_X.min(axis=0)
        )
        return self.data, self.labels_true

    def _gaussian_kernel(self, dist_sq):
        return np.exp(-0.5 * dist_sq / (self.h**2))

    def _find_attractor(self, x):
        curr_x = x.copy()
        for _ in range(200):
            diff = curr_x - self.data
            dist_sq = np.sum(diff**2, axis=1)
            weights = self._gaussian_kernel(dist_sq)

            weight_sum = np.sum(weights)
            if weight_sum == 0:
                return curr_x, 0

            next_x = np.dot(weights, self.data) / weight_sum
            if np.linalg.norm(next_x - curr_x) < self.eps:
                # Standard density estimate
                density = weight_sum / (len(self.data) * (self.h ** self.data.shape[1]))
                return next_x, density
            curr_x = next_x
        return curr_x, 0

    def _calculate_purity(self, clusters):
        if not clusters:
            return 0
        correct = 0
        for idxs in clusters.values():
            lbls = self.labels_true[idxs]
            correct += np.max(np.unique(lbls, return_counts=True)[1])
        return correct / len(self.labels_true)

    def fit_predict(self, xi):
        n_samples = self.data.shape[0]
        point_attractors, densities = [], []

        for i in range(n_samples):
            attr, dens = self._find_attractor(self.data[i])
            point_attractors.append(attr)
            densities.append(dens)

        clusters = defaultdict(list)
        cluster_attractors = {}
        cluster_id_cnt = 0

        # ARCHITECTURAL TWEAK:
        # Increase merge radius to h or h/2 to ensure points
        # traveling to the same 'hill' actually merge.
        merge_radius = self.h

        for i in range(n_samples):
            if densities[i] < xi:
                continue

            found = False
            for cid, rep in cluster_attractors.items():
                if np.linalg.norm(point_attractors[i] - rep) < merge_radius:
                    clusters[cid].append(i)
                    found = True
                    break

            if not found:
                cluster_attractors[cluster_id_cnt] = point_attractors[i]
                clusters[cluster_id_cnt].append(i)
                cluster_id_cnt += 1

        purity = self._calculate_purity(clusters)
        return clusters, cluster_attractors, purity



if __name__ == "__main__":
    model = DenclueClustering(eps=0.0001)
    model.load_data()

    h_final = [0.09, 0.095, 0.1]  # Best 0.095

    print(f"{'h':<6} | {'xi':<6} | {'Purity':<8} | {'Attractors':<10} | {'Sizes'}")
    print("-" * 60)

    for h_test in h_final:
        model.h = h_test
        for xi_test in np.linspace(0.1, 0.5, 40):
            # Using your class returns: clusters, cluster_attractors, purity
            cls, attractors, purity = model.fit_predict(xi_test)

            # Significant clusters only
            sizes = sorted([len(v) for v in cls.values() if len(v) > 5], reverse=True)

            if len(sizes) >= 2:
                # num_attr is simply the count of identified cluster centers
                num_attr = len(attractors)

                print(
                    f"{h_test:<6} | {xi_test:<6.3f} | {purity:<8.4f} | {num_attr:<10} | {sizes}"
                )

            # Success condition for Iris (3 species of 50 each)
            if len(sizes) == 3 and all(40 < s < 60 for s in sizes):
                print(
                    f"\n[SUCCESS] Optimal Split: h={h_test}, xi={xi_test:.3f}, Purity={purity:.4f}"
                )
                sys.exit()
