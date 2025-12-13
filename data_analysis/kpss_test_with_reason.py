import pandas as pd
import numpy as np
import warnings
import os
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.stattools import acf

# warnings.filterwarnings("ignore")

DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"

df = pd.read_csv(
    DATA_PATH,
    index_col=-1,
    parse_dates=[-1]
)

df.columns = df.columns.str.strip()

SEASONAL_LAG = 288   # daily seasonality for 5-minute data

def kpss_test(series, regression="c"):
    series = series.dropna()
    if len(series) < 50:
        return np.nan
    _, pval, _, _ = kpss(series, regression=regression, nlags="auto")
    return pval

def has_seasonality(series, lag=288, threshold=0.3):
    series = series.dropna()
    if len(series) < lag * 2:
        return False
    acf_vals = acf(series, nlags=lag + 1, fft=True)
    return abs(acf_vals[lag]) > threshold

def has_trend(series):
    series = series.dropna()
    if len(series) < 50:
        return False
    t = np.arange(len(series))
    slope = np.polyfit(t, series.values, 1)[0]
    return abs(slope) > 1e-6


results = []

for col in df.columns:
    ts = df[col].dropna()

    kpss_p = kpss_test(ts, regression="c")

    if kpss_p > 0.05:
        cause = "Stationary"
    else:
        kpss_trend_p = kpss_test(ts, regression="ct")
        trend_present = kpss_trend_p > 0.05 or has_trend(ts)

        seasonal_present = has_seasonality(ts, SEASONAL_LAG)

        ts_seasonal = ts.diff(SEASONAL_LAG).dropna()
        kpss_seasonal_p = kpss_test(ts_seasonal, regression="c")

        if seasonal_present and kpss_seasonal_p > 0.05:
            cause = "Seasonality"
        elif trend_present and not seasonal_present:
            cause = "Trend / Drift"
        elif trend_present and seasonal_present:
            cause = "Trend + Seasonality"
        else:
            cause = "Unknown / Complex"

    results.append({
        "column": col,
        "KPSS_pvalue": kpss_p,
        "Diagnosed_cause": cause
    })


diagnosis_df = pd.DataFrame(results)

print("\n=== KPSS NON-STATIONARITY DIAGNOSIS ===\n")
print(diagnosis_df)


OUTPUT_DIR = "stationary_tests"
OUTPUT_FILE = "kpss_results_with_reason.txt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

with open(output_path, "w") as f:
    f.write("KPSS NON-STATIONARITY DIAGNOSIS:\n\n")
    f.write(diagnosis_df.to_string())

print(f"\nResults written to: {output_path}")
