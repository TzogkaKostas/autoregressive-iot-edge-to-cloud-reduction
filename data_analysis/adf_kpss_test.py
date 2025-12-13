import os
import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.stattools import adfuller, kpss, acf

warnings.filterwarnings("ignore")

DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"

df = pd.read_csv(
    DATA_PATH,
    index_col=-1,
    parse_dates=[-1]
)

df.columns = df.columns.str.strip()

SEASONAL_LAG = 288   # daily seasonality for 5-minute data

def adf_test(series):
    series = series.dropna()
    if len(series) < 50:
        return np.nan, np.nan
    stat, pval, _, _, _, _ = adfuller(series, autolag="AIC")
    return stat, pval


def kpss_test(series, regression="c"):
    series = series.dropna()
    if len(series) < 50:
        return np.nan
    _, pval, _, _ = kpss(series, regression=regression, nlags="auto")
    return pval


def has_seasonality(series, lag=SEASONAL_LAG, threshold=0.3):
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

    print("\n===================================")
    print(f"Processing variable: {col}")
    print("===================================")

    # --- ADF ---
    adf_stat, adf_p = adf_test(ts)
    adf_result = "Stationary" if adf_p <= 0.05 else "Non-stationary"

    # --- KPSS (level) ---
    kpss_p = kpss_test(ts, regression="c")
    kpss_result = "Stationary" if kpss_p > 0.05 else "Non-stationary"

    # --- Joint conclusion ---
    if adf_result == "Stationary" and kpss_result == "Stationary":
        conclusion = "Stationary"
    elif adf_result == "Non-stationary" and kpss_result == "Non-stationary":
        conclusion = "Non-stationary"
    else:
        conclusion = "Inconclusive"

    # =====================
    # Non-stationarity cause diagnosis (KPSS-based)
    # =====================
    if kpss_p > 0.05:
        cause = "Stationary"
    else:
        kpss_trend_p = kpss_test(ts, regression="ct")
        trend_present = (kpss_trend_p is not np.nan and kpss_trend_p > 0.05) or has_trend(ts)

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
        "ADF_stat": adf_stat,
        "ADF_pvalue": adf_p,
        "ADF_result": adf_result,
        "KPSS_pvalue": kpss_p,
        "KPSS_cause": cause,
        "KPSS_result": kpss_result,
        "Conclusion": conclusion
    })


results_df = pd.DataFrame(results)
results_df = results_df.sort_values("ADF_pvalue")

print("\n=== ADF + KPSS STATIONARITY ===\n")
print(results_df)


OUTPUT_DIR = "stationary_tests"
OUTPUT_FILE = "adf_kpss_results.txt"

os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

with open(output_path, "w") as f:
    f.write("ADF + KPSS STATIONARITY TESTS\n")
    f.write(results_df.to_string(float_format="%.6f"))

print(f"\nResults written to: {output_path}")
