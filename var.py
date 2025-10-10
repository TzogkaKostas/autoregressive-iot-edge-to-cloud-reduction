import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests

# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)
print(df) 
print(df.columns)


original_stream = df.iloc[:, :].values.tolist()
# original_stream = df.values.tolist()


print(original_stream[0])

# Convert to array
X = np.array(original_stream)

# ---- Train/Test Split ----
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]

# ---- Fit VAR model ----
model = VAR(X_train)
# results = model.fit(maxlags=10)
results = model.fit(maxlags=1, ic="aic")
# results = model.fit(5)

print("\nStep 3: Forecasting")
lag_order = results.k_ar  # number of lags actually used
print("Optimal lag order:", lag_order)

# Forecast length = size of test set
forecast = results.forecast(X_train[-lag_order:], steps=len(X_test))

# ---- Convert forecasts to DataFrame ----
forecast_df = pd.DataFrame(forecast, index=range(train_size, train_size+len(X_test)), 
                           columns=[f"var{i}" for i in range(X.shape[1])])

# ---- Compare with true values ----
true_df = pd.DataFrame(X_test, index=range(train_size, train_size+len(X_test)), 
                       columns=[f"var{i}" for i in range(X.shape[1])])

# Example metric: RMSE per variable
rmse = np.sqrt(((forecast_df - true_df) ** 2).mean())
print("\nRMSE per variable:\n", rmse)

# Optional: show first few predictions vs true
# comparison = pd.concat([true_df.head(), forecast_df.head()], axis=1, 
#                        keys=["True", "Predicted"])
# print("\nComparison (first few rows):\n", comparison)

# print(true_df.head())
print(true_df[:10])
print(len(true_df))
# print(forecast_df.head())
print(forecast_df[:10])

