'''
a) Write y_hat as a linear combination of b and c.
b) What is the yhat vector?
'''

import numpy as np
from fractions import Fraction

# Define the vectors
y = np.array([1, 4, 2])
b = np.array([1, 1, 0])
c = np.array([0, 1, 2])

# Construct matrix A with b and c as columns
A = np.column_stack((b, c))

# Calculate the components of the normal equation: (A.T @ A) * x = A.T @ y
ATA = A.T @ A
ATy = A.T @ y

# Solve for the coefficients x = [c1, c2]
weights = np.linalg.solve(ATA, ATy)

# Calculate the projection vector y_hat
y_hat = A @ weights

# Display results in fractional form for precision
weights_frac = [Fraction(val).limit_denominator() for val in weights]
y_hat_frac = [Fraction(val).limit_denominator() for val in y_hat]

print(f"a) Coefficients (c1, c2): {weights_frac}")
print(f"b) y_hat vector: {y_hat_frac}")
