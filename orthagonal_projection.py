"""
Given the line y=-(1/3)x, find the distance of the point (2 2)^T from the line, using orthagonal projection.
Hint: Conver the line into a vector and then do the orthogonal projection.
"""

import numpy as np

p = np.array([2, 2])
v = np.array([3, -1])

# Projection of p onto v
proj_v_p = (np.dot(p, v) / np.dot(v, v)) * v

# Distance vector
d_vec = p - proj_v_p

# Distance (norm)
distance = np.linalg.norm(d_vec)

print(f"{proj_v_p=}")
print(f"{d_vec=}")
print(f"{distance=}")
