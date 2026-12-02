import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__":
    print("--- Unit II: Patsy & ML ---")
    df = pd.read_csv("data/rays.csv")
    
    formula = "render_noise ~ samples + bounce_depth + samples:bounce_depth"
    y, X = patsy.dmatrices(formula, df, return_type='dataframe')
    
    X_sm = sm.add_constant(X)
    model = sm.OLS(y, X_sm).fit()
    print(f"Statsmodels R-squared: {model.rsquared:.4f}")
  
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print(f"Sklearn Pipeline MSE: {mean_squared_error(y_test, preds):.4f}")
