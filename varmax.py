import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.varmax import VARMAX

# ---- Load your dataset ----
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)
print(df.head())
print(df.columns)

# ---- Select first 2 numeric columns ----
X = df.iloc[:, :2].astype(float).values

# ---- Train/Test Split ----
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]

# ---- Convert to DataFrames with column names ----
cols = [f"var{i}" for i in range(X.shape[1])]
train_df = pd.DataFrame(X_train, columns=cols)
test_df = pd.DataFrame(X_test, columns=cols)

# ---- Fit VARMAX model ----
print("\nFitting VARMAX model...")
model = VARMAX(train_df, order=(2,1))  # (p,q) = AR(2), MA(1)
results = model.fit(disp=False)
print(results.summary())

# ---- Forecast ----
print("\nForecasting...")
n_forecast = len(test_df)
forecast_res = results.get_forecast(steps=n_forecast)
forecast_df = forecast_res.predicted_mean.reset_index(drop=True)
true_df = test_df.reset_index(drop=True)

# ---- Evaluate RMSE ----
rmse = np.sqrt(((forecast_df - true_df) ** 2).mean())
print("\nRMSE per variable:\n", rmse)

# ---- Print true vs predicted (first few rows) ----
comparison = pd.concat([true_df.head(), forecast_df.head()], axis=1, keys=["True", "Predicted"])
print("\nTrue vs Predicted (first few rows):\n")
print(comparison)
