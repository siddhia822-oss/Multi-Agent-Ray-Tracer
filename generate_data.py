import numpy as np
import pandas as pd
import os

def generate_data():
    os.makedirs("data", exist_ok=True)
    np.random.seed(42)
    n = 5000  
  
    origins = np.random.uniform(-1, 1, (n, 3)) #generating rays
    directions = np.random.uniform(-1, 1, (n, 3))
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    
    bounce_depth = np.random.choice([1, 2, 3], size=n)
    samples = np.random.choice([16, 64, 256], size=n)
    
    noise = (bounce_depth * 0.15) + (100.0 / samples) + np.random.normal(0, 0.05, n)
    
    df = pd.DataFrame({
        'ox': origins[:,0], 'oy': origins[:,1], 'oz': origins[:,2],
        'dx': directions[:,0], 'dy': directions[:,1], 'dz': directions[:,2],
        'bounce_depth': bounce_depth,
        'samples': samples,
        'render_noise': noise
    })
    df.to_csv("data/rays.csv", index=False)
    print("✅ Data generated: data/rays.csv")

if __name__ == "__main__":
    generate_data()
