import pandas as pd
import numpy as np
from darts import TimeSeries
from darts.models import VARIMA
from darts.metrics import rmse
from darts.dataprocessing.transformers import Scaler

# Limit how many variables we feed into VARIMA (handles wide datasets better)
MAX_VARIABLES = 10
TIME_COL = ' TIMESTAMP'

# -------------------------------------------------------
# Load dataset
# -------------------------------------------------------
# df = pd.read_csv("DATASET_CMA_CGM_NERVAL_5min.csv", index_col=-1)
# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv')

# Pick correct time column name
time_col = TIME_COL if TIME_COL in df.columns else 'TIMESTAMP'
if time_col not in df.columns:
    raise ValueError("Could not find timestamp column")

# Keep only numeric variables and cap their count
value_cols = [c for c in df.columns if c != time_col]
numeric_cols = df[value_cols].select_dtypes(include=[np.number]).columns.tolist()
dropped_non_numeric = [c for c in value_cols if c not in numeric_cols]
if dropped_non_numeric:
    print("Dropping non-numeric columns:", dropped_non_numeric)

if len(numeric_cols) > MAX_VARIABLES:
    ranked = df[numeric_cols].var().sort_values(ascending=False)
    selected_cols = list(ranked.head(MAX_VARIABLES).index)
    print(f"Using top {len(selected_cols)} variables by variance out of {len(numeric_cols)} total.")
else:
    selected_cols = numeric_cols
    print(f"Using all {len(selected_cols)} numeric variables.")

df = df[[time_col] + selected_cols]

print(df.head())
print(df.columns)

# df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])

# Convert DataFrame → Darts TimeSeries (multivariate)
series = TimeSeries.from_dataframe(df, time_col=time_col)

# -------------------------------------------------------
# Train/test split
# -------------------------------------------------------
train_size = int(len(series) * 0.8)
train = series[:train_size]
test = series[train_size:]

print("Train length:", len(train))
print("Test length:", len(test))

scaler = Scaler()
train_scaled = scaler.fit_transform(train)
test_scaled = scaler.transform(test)

# ==========================================================
# 5. TRAIN VARIMA MODEL
# ----------------------------------------------------------
# IMPORTANT:
# - q MUST be 0 in large multivariate datasets (MA terms are unstable)
# - p small (1 or 2)
# ==========================================================
model = VARIMA(p=1, d=1, q=0)   # Equivalent to VAR(1)
model.fit(train_scaled)

# ==========================================================
# 6. FORECAST
# ==========================================================
forecast_scaled = model.predict(len(test_scaled))

# Unscale (bring back to original units)
forecast = scaler.inverse_transform(forecast_scaled)

# ==========================================================
# 7. EVALUATE RMSE PER VARIABLE
# ==========================================================
print("\nRMSE per variable:")
for col in series.components:
    score = rmse(
        test.univariate_component(col),
        forecast.univariate_component(col)
    )
    print(f"{col}: {score:.4f}")

# ==========================================================
# 8. PRINT FIRST PREDICTIONS
# ==========================================================
print("\nTrue values (head):")
print(test.all_values()[:5])

print("\nForecast values (head):")
print(forecast.all_values()[:5])
