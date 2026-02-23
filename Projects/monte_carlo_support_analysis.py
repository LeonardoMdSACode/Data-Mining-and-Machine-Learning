import os
import random
import requests
import numpy as np
import matplotlib.pyplot as plt

# Configuration
URL = "https://dataminingbook.info/projects/proj_mcsis/T10.txt"
FILE_NAME = "T10.txt"
ITEMSET_X = {"39", "704", "825"}
NUM_SAMPLES = 100
SAMPLE_SIZE = 10000
HYPOTHESIS_VALUE = 0.0106
TIMEOUT_SECONDS = 10


def get_data():
    """Retrieves data from disk or URL with error handling."""
    if os.path.exists(FILE_NAME):
        print(f"[*] Found '{FILE_NAME}' locally. Loading...")
        with open(FILE_NAME, "r") as f:
            content = f.read()
    else:
        print(f"[*] '{FILE_NAME}' not found. Downloading from {URL}...")
        try:
            # Added explicit timeout to prevent hanging
            response = requests.get(URL, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            content = response.text
            with open(FILE_NAME, "w") as f:
                f.write(content)
            print("[+] Download successful.")
        except requests.exceptions.RequestException as e:
            print(f"[!] Network error: {e}")
            return None

    return [set(line.split()) for line in content.strip().split("\n")]


def calculate_relative_support(data, itemset):
    """Computes the fraction of transactions containing the itemset."""
    count = sum(1 for transaction in data if itemset.issubset(transaction))
    return count / len(data)


def main():
    database = get_data()
    if not database:
        return

    # Utilizing db_size for transparency
    db_size = len(database)

    # Calculate Ground Truth
    actual_support = calculate_relative_support(database, ITEMSET_X)

    # Monte Carlo Sampling
    sample_supports = []
    for _ in range(NUM_SAMPLES):
        sample = random.choices(database, k=SAMPLE_SIZE)
        support = calculate_relative_support(sample, ITEMSET_X)
        sample_supports.append(support)

    # Statistical Evaluation
    mean_support = np.mean(sample_supports)
    std_support = np.std(sample_supports)
    lower_bound = np.percentile(sample_supports, 2.5)
    upper_bound = np.percentile(sample_supports, 97.5)

    # Results Output
    print(f"\n--- Statistics for Itemset {sorted(ITEMSET_X, key=int)} ---")
    print(f"Database Size:      {db_size:,} transactions")
    print(f"Actual Support:     {actual_support:.6f}")
    print(f"Sample Mean:        {mean_support:.6f}")
    print(f"Sample Std Dev:     {std_support:.6f}")
    print(f"95% CI Range:       [{lower_bound:.6f}, {upper_bound:.6f}]")

    # Hypothesis Testing
    within_ci = lower_bound <= HYPOTHESIS_VALUE <= upper_bound
    status = "ACCEPTED" if within_ci else "REJECTED"
    print(f"\nHypothesis (Support = {HYPOTHESIS_VALUE}): {status}")

    # Visualization
    plt.figure(figsize=(10, 5))
    plt.hist(sample_supports, bins=15, color="royalblue", edgecolor="white", alpha=0.8)
    plt.axvline(
        actual_support, color="red", lw=2, label=f"Actual ({actual_support:.4f})"
    )
    plt.axvline(
        HYPOTHESIS_VALUE,
        color="orange",
        ls="--",
        lw=2,
        label=f"Hypothesis ({HYPOTHESIS_VALUE})",
    )
    plt.title(f"Sampling Distribution (Trials={NUM_SAMPLES}, N={SAMPLE_SIZE})")
    plt.xlabel("Relative Support")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.show()


if __name__ == "__main__":
    main()
