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

df.index = pd.to_datetime(df.index)

# ----------------------------------------------------
# 2. Test functions
# ----------------------------------------------------
def adf_test(series):
    series = series.dropna()
    if len(series) < 10:
        return np.nan, np.nan
    stat, pval, _, _, _, _ = adfuller(series, autolag="AIC")
    return stat, pval

def kpss_test(series):
    series = series.dropna()
    if len(series) < 10:
        return np.nan, np.nan
    stat, pval, _, _ = kpss(series, regression="c", nlags="auto")
    return stat, pval

# ----------------------------------------------------
# 3. Run tests for all columns
# ----------------------------------------------------
results = []

for col in df.columns:
    adf_stat, adf_p = adf_test(df[col])
    kpss_stat, kpss_p = kpss_test(df[col])

    # Individual test decisions
    adf_result = "Stationary" if adf_p <= 0.05 else "Non-stationary"
    kpss_result = "Stationary" if kpss_p > 0.05 else "Non-stationary"

    # Combined conclusion
    if adf_result == "Stationary" and kpss_result == "Stationary":
        conclusion = "Stationary"
    elif adf_result == "Non-stationary" and kpss_result == "Non-stationary":
        conclusion = "Non-stationary"
    else:
        conclusion = "Inconclusive"

    results.append({
        "column": col,
        "ADF_stat": adf_stat,
        "ADF_pvalue": adf_p,
        "ADF_result": adf_result,
        "KPSS_stat": kpss_stat,
        "KPSS_pvalue": kpss_p,
        "KPSS_result": kpss_result,
        "Conclusion": conclusion
    })

# ----------------------------------------------------
# 4. Final summary table
# ----------------------------------------------------
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("ADF_pvalue")

print(results_df)

# Optional save
results_df.to_csv("stationarity_results_detailed.csv", index=False)
