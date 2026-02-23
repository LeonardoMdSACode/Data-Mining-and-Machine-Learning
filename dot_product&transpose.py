'''
v dot v = v transpose v
'''

import numpy as np

v = np.array([2, 3, 4])

# Dot product via method
dot_method = np.dot(v, v)

# Matrix multiplication (v transpose v)
# np.array is 1D by default, so @ handles it as a vector dot product
v_t_v = v.T @ v

print(f"v · v: {dot_method}")
print(f"v.T @ v: {v_t_v}")
