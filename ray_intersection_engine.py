import numpy as np
from numba import guvectorize, float64

@guvectorize([(float64[:], float64[:], float64[:])], '(n),(n)->()')
def ray_dot_product(direction, origin, result):
    res = 0.0
    for i in range(direction.shape[0]):
        res += direction[i] * origin[i]
    result[0] = res

if __name__ == "__main__":
    print("\n--- Unit III: NumPy & Numba ---")
    data = np.loadtxt("data/rays.csv", delimiter=",", skiprows=1)
    
    origins = data[:, 0:3]
    strides = (origins.strides[0] * 2, origins.strides[0], origins.strides[1])
    strided_origins = np.lib.stride_tricks.as_strided(origins, shape=(len(origins)-2, 3, 3), strides=strides)
    print(f"NumPy Strided Shape: {strided_origins.shape}")
    
    directions = data[:, 3:6]
    dot_products = ray_dot_product(directions, origins)
    print(f"Numba Ufunc Output (First 3 rays): {dot_products[:3]}")
    
    buckets = np.add.reduceat(dot_products, [0, 1000, 2000])
    print(f"np.add.reduceat Buckets: {buckets}")
