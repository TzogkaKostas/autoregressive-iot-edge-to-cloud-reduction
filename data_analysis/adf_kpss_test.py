import os
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
import warnings

# warnings.filterwarnings("ignore")

DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"

df = pd.read_csv(
    DATA_PATH,
    index_col=-1,
    parse_dates=[-1]
)

df.columns = df.columns.str.strip()

def adf_test(series):
    stat, pval, _, _, _, _ = adfuller(series, autolag="AIC")
    return stat, pval


def kpss_test(series):
    stat, pval, _, _ = kpss(series, regression="c", nlags="auto")
    return stat, pval



results = []
for col in df.columns:
    series = df[col].dropna()

    adf_stat, adf_p = adf_test(series)
    kpss_stat, kpss_p = kpss_test(series)

    adf_result = "Stationary" if adf_p <= 0.05 else "Non-stationary"
    kpss_result = "Stationary" if kpss_p > 0.05 else "Non-stationary"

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


results_df = pd.DataFrame(results)
# results_df = results_df.sort_values("ADF_pvalue")
print(results_df)


OUTPUT_DIR = "stationary_tests"
OUTPUT_FILE = "adf_and_kpss_results.txt"

os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

with open(output_path, "w") as f:
    f.write("ADF and KPSS Stationarity Test Results:\n")
    f.write(results_df.to_string(float_format="%.6f"))

print(f"\nResults written to: {output_path}")
