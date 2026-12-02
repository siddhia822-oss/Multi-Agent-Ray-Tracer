import pandas as pd
import numpy as np

class DegenerateNormalError(Exception):
    pass

class Material:
    def __init__(self, name): self.name = name

class Sphere:
    def __init__(self, center, radius, material: Material):
        self.center = np.array(center)
        self.radius = radius
        self.material = material
        
    def get_normal(self):
        if self.radius == 0:
            raise DegenerateNormalError("Radius cannot be zero!")
        return self.center / self.radius

class Camera:
    def __init__(self, position): self.position = np.array(position)

if __name__ == "__main__":
    print("--- Unit I: OOP & Pandas ---")
   
    mat = Material("Glass")
    sphere = Sphere([0,0,0], 2.0, mat)
    cam = Camera([0,0,-5])
    print(f"Sphere Normal: {sphere.get_normal()}")
    
    try:
        bad_sphere = Sphere([0,0,0], 0, mat)
        bad_sphere.get_normal()
    except DegenerateNormalError as e:
        print(f"Caught Exception: {e}")
      
    df = pd.read_csv("data/rays.csv")
    report = (
        df
        .pipe(lambda x: x[x['samples'] > 0])
        .assign(noise_squared=lambda x: x['render_noise'] ** 2)
        .groupby(['samples', 'bounce_depth'])
        .agg({'render_noise': ['mean', 'var']})
        .reset_index()
    )
    report.columns = ['samples', 'bounce_depth', 'mean_noise', 'variance_noise']
    print("\nPandas Benchmark (First 3 rows):")
    print(report.head(3).to_string(index=False))
