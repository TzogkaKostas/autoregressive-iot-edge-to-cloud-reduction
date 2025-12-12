import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
import warnings

warnings.filterwarnings("ignore")

# ----------------------------------------------------
# 1. Load dataset
# ----------------------------------------------------
df = pd.read_csv(
    'DATASET_CMA_CGM_NERVAL_5min.csv',
    index_col=-1
)

# Ensure datetime index
df.index = pd.to_datetime(df.index)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# ----------------------------------------------------
# 2. Stationarity test functions
# ----------------------------------------------------
def adf_test(series, signif=0.05):
    series = series.dropna()
    if len(series) < 10:
        return np.nan, np.nan

    result = adfuller(series, autolag='AIC')
    return result[0], result[1]   # statistic, p-value


def kpss_test(series, signif=0.05):
    series = series.dropna()
    if len(series) < 10:
        return np.nan, np.nan

    statistic, p_value, _, _ = kpss(series, regression='c', nlags='auto')
    return statistic, p_value


# ----------------------------------------------------
# 3. Run tests for ALL columns
# ----------------------------------------------------
results = []

for col in df.columns:
    series = df[col]

    adf_stat, adf_p = adf_test(series)
    kpss_stat, kpss_p = kpss_test(series)

    # Stationarity decision
    if adf_p <= 0.05 and kpss_p > 0.05:
        conclusion = "Stationary"
    elif adf_p > 0.05 and kpss_p <= 0.05:
        conclusion = "Non-stationary"
    else:
        conclusion = "Inconclusive"

    results.append({
        "column": col,
        "ADF_stat": adf_stat,
        "ADF_pvalue": adf_p,
        "KPSS_stat": kpss_stat,
        "KPSS_pvalue": kpss_p,
        "Conclusion": conclusion
    })

# ----------------------------------------------------
# 4. Results table
# ----------------------------------------------------
results_df = pd.DataFrame(results)

# Sort for readability
results_df = results_df.sort_values("ADF_pvalue")

print("\n=== Stationarity Test Summary ===")
print(results_df)

# ----------------------------------------------------
# 5. Save results (optional)
# ----------------------------------------------------
results_df.to_csv("stationarity_results_all_columns.csv", index=False)
