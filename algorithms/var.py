import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller


# =========================
# ---- Load Dataset ----
# =========================
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)

print("\n==============================")
print("DATA HEAD")
print("==============================")
print(df.head())

print("\nColumns:", df.columns.tolist())


# =========================
# ---- (Optional) Stationarity Check ----
# =========================
print("\n==============================")
print("ADF TEST (per variable)")
print("==============================")

for col in df.columns:
    pvalue = adfuller(df[col].dropna())[1]
    print(f"{col}: p-value = {pvalue:.4f}")


# =========================
# ---- Prepare Data ----
# =========================
X = df.values

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]


# =========================
# ---- Fit VAR Model ----
# =========================
model = VAR(X_train)

results = model.fit(maxlags=10, ic="aic")

print("\n==============================")
print("VAR SUMMARY")
print("==============================")
print(results.summary())

print("\nOptimal lag order:", results.k_ar)


# =========================
# ---- Forecast ----
# =========================
lag_order = results.k_ar

forecast = results.forecast(
    X_train[-lag_order:],
    steps=len(X_test)
)

cols = df.columns

forecast_df = pd.DataFrame(
    forecast,
    index=range(train_size, train_size + len(X_test)),
    columns=cols
)

true_df = pd.DataFrame(
    X_test,
    index=range(train_size, train_size + len(X_test)),
    columns=cols
)


# =========================
# ---- DEBUG: Print Values ----
# =========================
print("\n==============================")
print("LAST TRAINING VALUES")
print("==============================")
print(pd.DataFrame(X_train[-5:], columns=cols))

print("\n==============================")
print("FORECAST VALUES (first 10)")
print("==============================")
print(forecast_df.head(10))

print("\n==============================")
print("TRUE VALUES (first 10)")
print("==============================")
print(true_df.head(10))


print("\n==============================")
print("FORECAST DIFFERENCES (Δ)")
print("==============================")
forecast_diff = forecast_df.diff()
print(forecast_diff.head(10))

print("\nMax absolute change per variable:")
print(forecast_diff.abs().max())


print("\n==============================")
print("FORECAST - LAST TRAIN VALUE")
print("==============================")
last_train = pd.Series(X_train[-1], index=cols)
print(forecast_df.head(10) - last_train)


# =========================
# ---- Model Parameters ----
# =========================
print("\n==============================")
print("VAR COEFFICIENTS")
print("==============================")
print(results.params)


# =========================
# ---- Evaluate RMSE ----
# =========================
rmse = np.sqrt(((forecast_df - true_df) ** 2).mean())
print("\n==============================")
print("RMSE PER VARIABLE")
print("==============================")
print(rmse)

print("\nTest set length:", len(true_df))


# =========================
# ---- Plot True vs Forecast ----
# =========================
plt.style.use("seaborn-v0_8")

n_points = 3000
n_vars_to_plot = min(4, len(cols))

plot_index = true_df.index[:n_points]
vars_to_plot = cols[:n_vars_to_plot]


# ---- Single variable ----
var = vars_to_plot[0]

plt.figure(figsize=(14, 5))
plt.plot(plot_index, true_df[var].iloc[:n_points], label="True", linewidth=2)
plt.plot(plot_index, forecast_df[var].iloc[:n_points], label="Forecast", linestyle="--")

plt.title(f"VAR Forecast vs True — {var}")
plt.xlabel("Time Index")
plt.ylabel(var)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ---- Multiple variables ----
fig, axes = plt.subplots(
    n_vars_to_plot,
    1,
    figsize=(14, 3 * n_vars_to_plot),
    sharex=True
)

if n_vars_to_plot == 1:
    axes = [axes]

for i, var in enumerate(vars_to_plot):
    axes[i].plot(plot_index, true_df[var].iloc[:n_points], label="True", linewidth=2)
    axes[i].plot(plot_index, forecast_df[var].iloc[:n_points], label="Forecast", linestyle="--")
    axes[i].set_title(var)
    axes[i].grid(True)

axes[0].legend(loc="upper right")
plt.xlabel("Time Index")
plt.tight_layout()
plt.show()


# =========================
# ---- Residuals ----
# =========================
residuals = true_df[vars_to_plot] - forecast_df[vars_to_plot]

residuals.iloc[:n_points].plot(
    subplots=True,
    figsize=(14, 3 * n_vars_to_plot),
    title="Forecast Residuals"
)

plt.tight_layout()
plt.show()
