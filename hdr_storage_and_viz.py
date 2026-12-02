import numpy as np
import h5py
import matplotlib.pyplot as plt
from numba import njit, prange

@njit(parallel=True)
def monte_carlo_noise(n):
    noise = np.zeros(n)
    for i in prange(n):
        noise[i] = np.random.normal(0, 1)
    return noise

if __name__ == "__main__":
    print("\n--- Unit IV: HDF5 & Viz ---")
    
    data = np.loadtxt("data/rays.csv", delimiter=",", skiprows=1)
    with h5py.File("data/render_buffer.h5", "w") as f:
        f.create_dataset("aov_normals", data=data[:, 3:6]) # Storing ray directions as "AOV"
        print("HDF5 Dataset created: data/render_buffer.h5")
        
    noise = monte_carlo_noise(100000)
    print(f"Numba @njit Parallel Sum: {np.sum(noise):.2f}")
    
    plt.plot(noise[:500], color='blue', alpha=0.6)
    plt.title("Monte Carlo Noise Convergence")
    plt.xlabel("Sample")
    plt.ylabel("Noise Value")
    plt.savefig("data/convergence_curve.png")
    print("Plot saved: data/convergence_curve.png")
