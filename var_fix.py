import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

# ---- Load dataset ----
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)

# Convert last column (index) to datetime and set frequency
df.index = pd.to_datetime(df.index)
df = df.asfreq('5min')  # adjust if your data uses a different frequency

print("Data preview:")
print(df.head())
print("\nIndex info:")
print(df.index.dtype, df.index.is_monotonic_increasing, df.index.freq)

# ---- Select first N numeric variables ----
num_vars = 30
df = df.iloc[:, :num_vars].astype(float)
cols = df.columns.tolist()

# ---- Train/Test Split (preserve datetime index) ----
train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

# ---- Fit initial VAR model ----
print("\nFitting initial VAR model...")
model = VAR(train_df)
results = model.fit(maxlags=10, ic=None)  # fixed lag=1 for stability
lag_order = results.k_ar
print("Selected lag order:", lag_order)

# ---- Rolling 1-step-ahead forecasting ----
print("\nPerforming 1-step-ahead forecasting...")
predictions = []
history = train_df.copy()

for i in range(len(test_df)):
    # Use last lag_order observations for next prediction
    input_data = history.values[-lag_order:]
    forecast = results.forecast(y=input_data, steps=1)
    predictions.append(forecast[0])

    # Add the true next observation to the history
    next_obs = test_df.iloc[i:i+1]
    history = pd.concat([history, next_obs])



# ---- Build forecast DataFrame ----
forecast_df = pd.DataFrame(predictions, columns=cols, index=test_df.index)

# ---- Evaluate RMSE ----
rmse = np.sqrt(((forecast_df - test_df) ** 2).mean())
print("\nRMSE per variable:\n", rmse)

# ---- Print true vs predicted values ----
# comparison = pd.concat([test_df.head(), forecast_df.head()], axis=1, keys=["True", "Predicted"])
# print("\nTrue vs Predicted (first few rows):\n")
# print(comparison)

print("\nTest set length:", len(test_df))


# print(true_df.head())
print(test_df[:10])
print(len(test_df))
# print(forecast_df.head())
print(forecast_df[:10])
