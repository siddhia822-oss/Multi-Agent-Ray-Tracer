# Assignment 59: Multi-Agent Ray-Tracing & Neural Radiance Engine
**Course:** Advanced Python for Machine Learning (25CS03HT0301) | **Name:** Siddhi Ade

A high-performance 3D Ray-Tracing pipeline built in Python. It simulates light rays, benchmarks rendering noise, and uses Deep Learning for denoising.

## 📁 Structure
* `data/`: Stores generated datasets, HDF5 files, and plots.
* `generate_data.py`: Generates the synthetic 3D ray dataset.
* `scene_graph_pipeline.py`: OOP Scene-Graph (Sphere, Camera) & Pandas benchmarking.
* `noise_modeling.py`: Patsy formulas, statsmodels OLS, and sklearn Pipeline.
* `ray_intersection_engine.py`: NumPy strides, broadcasting, and Numba `@guvectorize`.
* `hdr_storage_and_viz.py`: HDF5 persistence for HDR buffers and Matplotlib plots.
* `spark_audit_module.py`: PySpark ETL logic packaged into a `.whl` file.
* `distributed_denoiser.py`: PySpark RDD rendering and PyTorch/Keras neural denoiser.
* `setup.py`: Build script for the `.whl` package.

## ⚙️ Setup & Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
