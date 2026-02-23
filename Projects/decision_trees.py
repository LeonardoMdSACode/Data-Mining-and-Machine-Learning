import os
import math
import requests
import pandas as pd
import numpy as np


class DecisionTree:
    def __init__(self, purity_threshold=0.95, size_threshold=5):
        self.purity_threshold = purity_threshold
        self.size_threshold = size_threshold
        self.tree = None

    def _entropy(self, y):
        """Calculates the entropy of a label distribution."""
        if len(y) == 0:
            return 0
        counts = y.value_counts()
        probabilities = counts / len(y)
        return -sum(p * math.log2(p) for p in probabilities if p > 0)

    def _get_purity(self, y):
        """Calculates purity as the frequency of the majority class."""
        if len(y) == 0:
            return 0
        return y.value_counts().max() / len(y)

    def _get_best_split(self, X, y):
        best_gain = -1
        best_split = None
        current_entropy = self._entropy(y)

        for column in X.columns:
            sorted_values = sorted(X[column].unique())
            # Calculate mid-points between consecutive distinct values
            mid_points = [
                (sorted_values[i] + sorted_values[i + 1]) / 2
                for i in range(len(sorted_values) - 1)
            ]

            for v in mid_points:
                left_mask = X[column] <= v
                right_mask = ~left_mask

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                # Calculate weighted entropy of split
                e_left = self._entropy(y[left_mask])
                e_right = self._entropy(y[right_mask])
                n = len(y)
                split_entropy = (len(y[left_mask]) / n) * e_left + (
                    len(y[right_mask]) / n
                ) * e_right
                gain = current_entropy - split_entropy

                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        "feature": column,
                        "value": v,
                        "gain": gain,
                        "left_indices": left_mask,
                        "right_indices": right_mask,
                    }
        return best_split

    def build(self, X, y):
        self.tree = self._grow_tree(X, y)

    def _grow_tree(self, X, y):
        size = len(y)
        purity = self._get_purity(y)
        majority_label = y.value_counts().idxmax()

        # Stopping criteria
        if purity >= self.purity_threshold or size <= self.size_threshold:
            return {
                "type": "leaf",
                "label": majority_label,
                "purity": purity,
                "size": size,
            }

        split = self._get_best_split(X, y)
        if not split:
            return {
                "type": "leaf",
                "label": majority_label,
                "purity": purity,
                "size": size,
            }

        # Recursive split
        left_node = self._grow_tree(X[split["left_indices"]], y[split["left_indices"]])
        right_node = self._grow_tree(
            X[split["right_indices"]], y[split["right_indices"]]
        )

        return {
            "type": "node",
            "feature": split["feature"],
            "value": split["value"],
            "gain": split["gain"],
            "left": left_node,
            "right": right_node,
        }

    def print_tree(self, node=None, depth=0):
        if node is None:
            node = self.tree

        indent = "    " * depth
        if node["type"] == "leaf":
            print(
                f"{indent}Leaf: label= {node['label']} purity= {node['purity']:.4g} size= {node['size']}"
            )
        else:
            print(
                f"{indent}Decision: {node['feature']} <= {node['value']:.4g} , Gain= {node['gain']:.7f}"
            )
            self.print_tree(node["left"], depth + 1)
            self.print_tree(node["right"], depth + 1)


def download_iris():
    filename = "iris.data"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        response = requests.get(url, timeout=7)
        # Ensure the download was successful before saving
        response.raise_for_status()
        with open(filename, "wb") as f:
            f.write(response.content)
    else:
        print(f"{filename} found. No need to download.")
    return filename


if __name__ == "__main__":
    # Data Acquisition
    data_file = download_iris()

    # Load and preprocess
    columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    df = pd.read_csv(data_file, names=columns).dropna()

    X = df.drop("class", axis=1)
    y = df["class"]

    # Model Execution
    dt = DecisionTree(purity_threshold=0.95, size_threshold=5)
    dt.build(X, y)
    dt.print_tree()
