import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma


def hypersphere_volume(d, r=1):
    return (np.pi**(d/2) * r**d) / gamma(d/2 + 1)


def hypersphere_radius_for_vol_1(d):
    # 1 = (pi^(d/2) * r^d) / gamma(d/2 + 1)
    # r^d = gamma(d/2 + 1) / pi^(d/2)
    return (gamma(d/2 + 1) / (np.pi**(d/2)))**(1/d)


def analyse_nearest_neighbors(n=10000, max_d=100):
    ratios = []
    d_mins = []
    d_maxs = []

    for d in range(1, max_d + 1):
        # Generate points in [0, 1]^d
        points = np.random.uniform(0, 1, (n, d))
        center = np.full(d, 0.5)
        # Euclidean distance
        distances = np.linalg.norm(points - center, axis=1)

        dn = np.min(distances)
        df = np.max(distances)

        d_mins.append(dn)
        d_maxs.append(df)
        ratios.append(dn / df)

    return range(1, max_d + 1), d_mins, d_maxs, ratios


def analyse_volume_fraction(n=10000, max_d=100):
    fractions_sphere = []
    fractions_shell = []
    dims = range(1, max_d + 1)
    epsilon = 0.01

    for d in dims:
        # Cube side 2, centered at 0: range [-1, 1]
        points = np.random.uniform(-1, 1, (n, d))

        # Inscribed sphere (r=1)
        dist_sq = np.sum(points**2, axis=1)
        in_sphere = np.sum(dist_sq <= 1.0)
        fractions_sphere.append(in_sphere / n)

        # Shell fraction (theoretical for precision)
        # Inner cube side: 2 - 2*epsilon
        # Volume ratio: ((2-2*eps)/2)^d = (1-eps)^d
        # Shell = 1 - (1-eps)^d
        fractions_shell.append(1 - (1 - epsilon)**d)

    return dims, fractions_sphere, fractions_shell


def diagonal_analysis(n=100000, dimensions=[10, 100, 1000]):
    results = {}
    for d in dimensions:
        # Half-diagonals are vectors from origin to corners: values in {-1, 1}
        # Generate two sets of n vectors
        u = np.random.choice([-1, 1], (n, d))
        v = np.random.choice([-1, 1], (n, d))

        # Cosine similarity: (u dot v) / (|u||v|)
        # |u| = sqrt(sum(1^2)) = sqrt(d)
        dot_products = np.sum(u * v, axis=1)
        cos_theta = dot_products / d
        # Clip for numerical stability
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angles = np.degrees(np.arccos(cos_theta))

        results[d] = {
            'angles': angles,
            'min': np.min(angles),
            'max': np.max(angles),
            'range': np.max(angles) - np.min(angles),
            'mean': np.mean(angles),
            'var': np.var(angles)
        }
    return results


# Execution and Plotting
plt.figure(figsize=(15, 12))

# 1. Hypersphere Volume
dims_v = np.arange(1, 51)
vols = [hypersphere_volume(d) for d in dims_v]
plt.subplot(3, 2, 1)
plt.plot(dims_v, vols)
plt.title("Unit Hypersphere Volume vs Dimension")
plt.xlabel("Dimension (d)")
plt.ylabel("Volume")

# 2. Hypersphere Radius
dims_r = np.arange(1, 101)
radii = [hypersphere_radius_for_vol_1(d) for d in dims_r]
plt.subplot(3, 2, 2)
plt.plot(dims_r, radii)
plt.title("Radius for Volume=1 vs Dimension")
plt.xlabel("Dimension (d)")
plt.ylabel("Radius")

# 3. Nearest Neighbors
dims_nn, dn, df, ratios = analyse_nearest_neighbors()
plt.subplot(3, 2, 3)
plt.plot(dims_nn, dn, label='Min Dist')
plt.plot(dims_nn, df, label='Max Dist')
plt.title("NN Distances vs Dimension")
plt.legend()

plt.subplot(3, 2, 4)
plt.plot(dims_nn, ratios)
plt.title("Ratio (Min/Max Dist) vs Dimension")

# 4. Volume Fraction
dims_f, f_sphere, f_shell = analyse_volume_fraction()
plt.subplot(3, 2, 5)
plt.plot(dims_f, f_sphere)
plt.title("Fraction of Volume in Inscribed Sphere")

# Binary search for shell 100%
eps = 0.01
low, high = 1, 2000
target_d = 2000
while low <= high:
    mid = (low + high) // 2
    vol = 1 - (1 - eps)**mid
    if vol >= 0.9999:
        target_d = mid
        high = mid - 1
    else:
        low = mid + 1

print(f"Dimension where shell fraction ≈ 100%: {target_d}")
print(f"Dimension where sphere fraction ≈ 0: {next(i for i, v in enumerate(f_sphere) if v < 1e-4) if any(v < 1e-4 for v in f_sphere) else 'Out of range'}")

# 5. Diagonals
diag_data = diagonal_analysis()
plt.subplot(3, 2, 6)
for d, stats in diag_data.items():
    plt.hist(stats['angles'], bins=50, density=True, alpha=0.5, label=f'd={d}')
    print(f"d={d}: Mean={stats['mean']:.2f}, Var={stats['var']:.2f}, Range={stats['range']:.2f}")
plt.title("EPMF of Angles between Diagonals")
plt.legend()

plt.tight_layout()
plt.show()
