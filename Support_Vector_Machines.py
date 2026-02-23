'''
Quiz 5: Find the canonical hyperplane equation for h(x),
given that red points are from class $+1$ and green points are from class $-1$.
'''

import numpy as np
from sklearn import svm
import matplotlib.pyplot as plt

# Data points from the image
X = np.array([[2, 2], [3, 3], [-1, -1], [-1, -2], [-2, -2]])
y = np.array([1, 1, -1, -1, -1])

# Fit SVM with a linear kernel (Hard Margin: large C)
clf = svm.SVC(kernel='linear', C=1000)
clf.fit(X, y)

# Get weights and bias
w = clf.coef_[0]
b = clf.intercept_[0]

print(f"Weights (w): {w}")
print(f"Bias (b): {b}")
print(f"Support Vectors: \n{clf.support_vectors_}")

# Verification of Canonical property: min(y * (w*x + b)) should be 1
functional_margins = y * (X @ w + b)
print(f"Functional Margins: {functional_margins}")
print(f"Min Functional Margin: {np.min(functional_margins)}")

# Visualization
plt.scatter(X[y == 1, 0], X[y == 1, 1], color='red', label='Class +1')
plt.scatter(X[y == -1, 0], X[y == -1, 1], color='green', marker='s', label='Class -1')

# Plot decision boundary
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

xx = np.linspace(xlim[0], xlim[1], 30)
yy = np.linspace(ylim[0], ylim[1], 30)
YY, XX = np.meshgrid(yy, xx)
xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z = clf.decision_function(xy).reshape(XX.shape)

ax.contour(XX, YY, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])
plt.axhline(0, color='black', lw=1)
plt.axvline(0, color='black', lw=1)
plt.grid(True, linestyle=':')
plt.legend()
plt.title("SVM Canonical Hyperplane")
plt.savefig('svm_solution.png')
