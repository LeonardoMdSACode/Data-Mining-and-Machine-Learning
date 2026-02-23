import os
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


class BayesClassifier:
    """
    Bayes Classifier for MLOps pipelines.
    Supports Full and Naive covariance structures.
    """

    def __init__(self, mode: str = "full"):
        if mode not in ["full", "naive"]:
            raise ValueError("Mode must be 'full' or 'naive'")
        self.mode = mode
        self.classes: np.ndarray | None = None
        self.params: dict[Any, dict[str, Any]] = {}
        self.n_features: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        for c in self.classes:
            X_c = X[y == c]
            # Regularization for stability in small bootstrap samples
            if len(X_c) <= 1:
                mean = np.mean(X, axis=0)
                cov = np.eye(self.n_features)
            else:
                mean = np.mean(X_c, axis=0)
                cov = np.cov(X_c, rowvar=False)

            if self.mode == "naive":
                cov = np.diag(np.diag(cov))

            # Tikhonov regularization
            cov += np.eye(self.n_features) * 1e-6

            self.params[c] = {
                "mean": mean,
                "inv_cov": np.linalg.inv(cov),
                "log_det_cov": np.log(np.linalg.det(cov)),
                "prior": len(X_c) / len(X)
            }

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = []
        for x in X:
            log_posteriors = []
            for c in self.classes:
                p = self.params[c]
                diff = x - p["mean"]
                # Log-likelihood to prevent numerical underflow
                exponent = -0.5 * np.dot(np.dot(diff.T, p["inv_cov"]), diff)
                log_prob = exponent - 0.5 * (
                    self.n_features * np.log(2 * np.pi) + p["log_det_cov"]
                )
                log_posteriors.append(log_prob + np.log(p["prior"]))
            preds.append(self.classes[np.argmax(log_posteriors)])
        return np.array(preds)


def get_data(filepath: str = "iris.data") -> pd.DataFrame:
    """Check local directory before fetching from UCI Repository."""
    cols = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    if os.path.exists(filepath):
        return pd.read_csv(filepath, names=cols)

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    return pd.read_csv(url, names=cols)


def evaluate_significance(X: np.ndarray, y: np.ndarray, k: int = 30) -> np.ndarray:
    """Bootstrap evaluation loop."""
    n = X.shape[0]
    diffs = []

    for _ in range(k):
        idx = np.random.choice(n, n, replace=True)
        oob = np.array([i for i in range(n) if i not in idx])

        if len(oob) == 0:
            continue

        # Full Bayes
        fb = BayesClassifier(mode="full")
        fb.fit(X[idx], y[idx])
        fb_err = np.mean(fb.predict(X[oob]) != y[oob])

        # Naive Bayes
        nb = BayesClassifier(mode="naive")
        nb.fit(X[idx], y[idx])
        nb_err = np.mean(nb.predict(X[oob]) != y[oob])

        diffs.append(fb_err - nb_err)
    return np.array(diffs)


if __name__ == "__main__":
    # Config
    K_ROUNDS = 30
    CONF_LEVELS = [0.95, 0.99]

    # Data
    df = get_data()
    X_raw, y_raw = df.iloc[:, :-1].values, df.iloc[:, -1].values

    # Execution
    results = evaluate_significance(X_raw, y_raw, k=K_ROUNDS)

    # Statistics
    mu = np.mean(results)
    std = np.std(results, ddof=1)
    t_stat = (mu * np.sqrt(len(results))) / std
    dof = len(results) - 1

    print(f"--- Paired t-Test (Bootstrap K={len(results)}) ---")
    print(f"Mean Error Diff: {mu:.4f} | t-stat: {abs(t_stat):.4f}")

    for alpha in CONF_LEVELS:
        crit = stats.t.ppf(1 - (1 - alpha) / 2, dof)
        result = "Significant" if abs(t_stat) > crit else "Not Significant"
        print(f"Confidence {alpha}: Critical {crit:.4f} -> {result}")
