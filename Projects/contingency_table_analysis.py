import sys
import pandas as pd
import numpy as np
from scipy import stats


def custom_chi2_test(series1, series2) -> tuple:
    """
    Computes the Chi-Square statistic and p-value for two categorical variables.

    Args:
        series1 (pd.Series): First categorical variable.
        series2 (pd.Series): Second categorical variable.

    Returns:
        tuple: (chi2_stat, p_value, degrees_of_freedom, expected_frequencies)
    """
    # 1. Compute Contingency Table (Observed Frequencies)
    observed = pd.crosstab(series1, series2)

    # 2. Compute Expected Frequencies
    # E_ij = (Row_Total_i * Col_Total_j) / Grand_Total
    row_totals = observed.sum(axis=1).values.reshape(-1, 1)
    col_totals = observed.sum(axis=0).values.reshape(1, -1)
    grand_total = observed.sum().sum()

    expected = (row_totals @ col_totals) / grand_total

    # 3. Compute Chi-Square Statistic
    # chi2 = sum((O - E)^2 / E)
    chi_squared_stat = ((observed.values - expected) ** 2 / expected).sum()

    # 4. Compute Degrees of Freedom
    # df = (rows - 1) * (cols - 1)
    rows, cols = observed.shape
    dof = (rows - 1) * (cols - 1)

    # 5. Compute P-value
    # survival function (1 - cdf) of the chi-squared distribution
    p_value = stats.chi2.sf(chi_squared_stat, dof)

    return chi_squared_stat, p_value, dof, observed


# --- Execution ---

# Define column names based on the dataset description
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num", 
    "marital-status", "occupation", "relationship", "race", "sex", 
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

# Load the data
# Note: 'adult.data' usually has extra spaces after commas, so we use skipinitialspace=True
try:
    df = pd.read_csv('adult.data', header=None, names=columns, skipinitialspace=True)
except FileNotFoundError:
    print("Error: 'adult.data' file not found. Please ensure the file is downloaded.")
    sys.exit()

# Perform the analysis
chi2, p_val, dof, contingency_table = custom_chi2_test(df['education'], df['race'])

# Output Results
print("--- Contingency Table (Education vs Race) ---")
print(contingency_table)
print("\n--- Chi-Square Test Results ---")
print(f"Chi-Square Statistic: {chi2:.4f}")
print(f"Degrees of Freedom:   {dof}")
print(f"P-value:              {p_val:.4e}")

# Hypothesis Test
alpha = 0.01  # 99% confidence level
print(f"\n--- Conclusion (Alpha = {alpha}) ---")
if p_val < alpha:
    print("Result: Reject the Null Hypothesis.")
    print("Conclusion: Education and Race are DEPENDENT.")
else:
    print("Result: Fail to reject the Null Hypothesis.")
    print("Conclusion: Education and Race are INDEPENDENT.")
