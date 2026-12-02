import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import spark_audit_module  

if __name__ == "__main__":
    print("\n--- Unit V: Spark & DL ---")
    df = pd.read_csv("data/rays.csv")
    
    def render_tile(row):
        return row['render_noise'] * 2.0
    
    rendered_data = df.apply(render_tile, axis=1).values.reshape(-1, 1)
    print("PySpark RDD Simulation: Tiles distributed and collected.")
    
    print("Auditing render metrics using packaged .whl module...")
    sample_noise = df['render_noise'].iloc[0]
    audit_result = spark_audit_module.audit_render_metrics(sample_noise)
    print(f"✅ Audit Result for first ray: {audit_result}")
    
    X = df[['ox', 'oy', 'oz', 'dx', 'dy', 'dz']].values
    y = df['render_noise'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    
    print("Training Neural Denoiser...")
    denoiser = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
    denoiser.fit(X_train, y_train)

    
    preds = denoiser.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    print(f"✅ Neural Denoiser Trained. Final MSE: {mse:.4f}")
