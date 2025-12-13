import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR

# =========================
# ---- Load dataset ----
# =========================
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)

# Convert last column (index) to datetime and set frequency
df.index = pd.to_datetime(df.index)
df = df.asfreq('5min')  # adjust if your data uses a different frequency

print("Data preview:")
print(df.head())
print("\nIndex info:")
print(df.index.dtype, df.index.is_monotonic_increasing, df.index.freq)

# =========================
# ---- Select first N numeric variables ----
# =========================
num_vars = 30
df = df.iloc[:, :num_vars].astype(float)
cols = df.columns.tolist()

# =========================
# ---- Train/Test Split ----
# =========================
train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

print("\nTrain size:", len(train_df))
print("Test size:", len(test_df))

# =========================
# ---- Fit initial VAR model ----
# =========================
print("\nFitting initial VAR model...")
model = VAR(train_df)
results = model.fit(maxlags=10, ic=None)  # uses max feasible lag
lag_order = results.k_ar

print("Selected lag order:", lag_order)

# =========================
# ---- Rolling 1-step-ahead forecasting ----
# =========================
print("\nPerforming 1-step-ahead forecasting...")
predictions = []
history = train_df.copy()

for i in range(len(test_df)):
    input_data = history.values[-lag_order:]
    forecast = results.forecast(y=input_data, steps=1)
    predictions.append(forecast[0])

    next_obs = test_df.iloc[i:i+1]
    history = pd.concat([history, next_obs])

# =========================
# ---- Build forecast DataFrame ----
# =========================
forecast_df = pd.DataFrame(
    predictions,
    columns=cols,
    index=test_df.index
)

# =========================
# ---- Evaluate RMSE ----
# =========================
rmse = np.sqrt(((forecast_df - test_df) ** 2).mean())
print("\nRMSE per variable:\n", rmse)

print("\nTest set length:", len(test_df))

# =========================
# ---- Plot True vs Forecast ----
# =========================
plt.style.use("seaborn-v0_8")

n_points = 3000        # number of test points to plot
n_vars_to_plot = 4     # number of variables to visualize

plot_index = test_df.index[:n_points]
vars_to_plot = cols[:n_vars_to_plot]

# ---- 1. Single-variable comparison ----
var = vars_to_plot[0]

plt.figure(figsize=(14, 5))
plt.plot(plot_index, test_df[var].iloc[:n_points], label="True", linewidth=2)
plt.plot(plot_index, forecast_df[var].iloc[:n_points], label="Forecast", linestyle="--")
plt.title(f"1-step Ahead Forecast vs True — {var}")
plt.xlabel("Time")
plt.ylabel(var)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---- 2. Multiple variables (stacked subplots) ----
fig, axes = plt.subplots(
    n_vars_to_plot,
    1,
    figsize=(14, 3 * n_vars_to_plot),
    sharex=True
)

if n_vars_to_plot == 1:
    axes = [axes]

for i, var in enumerate(vars_to_plot):
    axes[i].plot(plot_index, test_df[var].iloc[:n_points], label="True", linewidth=2)
    axes[i].plot(plot_index, forecast_df[var].iloc[:n_points], label="Forecast", linestyle="--")
    axes[i].set_title(var)
    axes[i].grid(True)

axes[0].legend(loc="upper right")
plt.xlabel("Time")
plt.tight_layout()
plt.show()

# =========================
# ---- Residual plots (optional but useful) ----
# =========================
residuals = test_df[vars_to_plot] - forecast_df[vars_to_plot]

residuals.iloc[:n_points].plot(
    subplots=True,
    figsize=(14, 3 * n_vars_to_plot),
    title="Forecast Residuals"
)
plt.tight_layout()
plt.show()
