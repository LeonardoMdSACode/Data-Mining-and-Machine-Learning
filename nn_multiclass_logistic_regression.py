'''
Quiz #4 regarding Multiclass Logistic Regression.
'''

import numpy as np

# Data points (1, A1, A2) - including intercept bias
x = np.array([
    [1, 1, 2],
    [1, 2, 1],
    [1, 2, 2]
])

# Weights
w1 = np.array([1, 0, 1])
w2 = np.array([1, 1, 1])
w3 = np.array([0, 0, 0])
weights = [w1, w2, w3]

# Corresponding classes (indices: 0 for C1, 1 for C2, 2 for C3)
y_true = [0, 1, 2]

likelihood_parts = []
probs = []

for i, xi in enumerate(x):
    # Calculate scores (dot products)
    scores = [np.dot(wj, xi) for wj in weights]

    # Probabilities
    exp_scores = [f"e^{s}" if s != 0 else "1" for s in scores]
    denominator_str = " + ".join(exp_scores)

    # Get true class score
    true_score = scores[y_true[i]]
    numerator_str = f"e^{true_score}" if true_score != 0 else "1"

    likelihood_parts.append(f"({numerator_str} / ({denominator_str}))")

    # Numeric calculation for verification (though symbolic is requested)
    num_probs = np.exp(scores) / np.sum(np.exp(scores))
    probs.append(num_probs[y_true[i]])

final_expr = " * ".join(likelihood_parts)
numeric_likelihood = np.prod(probs)

print("Observation dot products:")
for i in range(3):
    dots = [np.dot(wj, x[i]) for wj in weights]
    print(f"x{i+1}: {dots}")

print("\nLikelihood expression:")
print(final_expr)
print(f"\nNumeric Likelihood (for reference): {numeric_likelihood}")
