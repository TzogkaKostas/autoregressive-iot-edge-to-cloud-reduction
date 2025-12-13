import os
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

# ============================
# CONFIG
# ============================
DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
OUTPUT_DIR = "stats_per_variable"

ROLLING_WINDOW = 300     # 1 day (5 min data)
AR_LAGS = 12             # 1 hour

# ============================
# LOAD DATA
# ============================
df = pd.read_csv(
    DATA_PATH,
    index_col=-1,
    parse_dates=[-1]
)

df.columns = df.columns.str.strip()

df = df.sort_index()
df = df.asfreq("5T")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ============================
# HELPERS
# ============================
def compute_stats(series: pd.Series) -> dict:
    s = series.dropna()
    return {
        "count": s.count(),
        "mean": round(s.mean(), 4),
        "variance": round(s.var(), 4),
        "std": round(s.std(), 4),
        "min": round(s.min(), 4),
        "max": round(s.max(), 4),
        "median": round(s.median(), 4),
        "q25": round(s.quantile(0.25), 4),
        "q75": round(s.quantile(0.75), 4),
        "IQR": round(s.quantile(0.75) - s.quantile(0.25), 4),
        "skew": round(s.skew(), 4),
        "kurtosis": round(s.kurtosis(), 4),
        "missing_ratio": round(1.0 - len(s) / len(series), 4),
    }


def fmt(v):
    return round(v, 4) if pd.notna(v) else v


def write_raw_with_stats(path, series):
    stats = compute_stats(series)

    with open(path, "w", encoding="utf-8") as f:
        f.write("# SUMMARY STATISTICS (RAW VALUES)\n")
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

        f.write("\n# value,timestamp\n")
        for ts, v in series.items():
            f.write(f"{fmt(v)},{ts}\n")


def write_residuals_with_stats(path, series):
    stats = compute_stats(series)

    with open(path, "w", encoding="utf-8") as f:
        f.write("# SUMMARY STATISTICS (AR RESIDUALS)\n")
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

        f.write("\n# value,timestamp\n")
        for ts, v in series.items():
            f.write(f"{fmt(v)},{ts}\n")


def write_series(path, series):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# value,timestamp\n")
        for ts, v in series.items():
            f.write(f"{fmt(v)},{ts}\n")

# ============================
# MAIN LOOP
# ============================
for idx, col in enumerate(df.columns):

    print(f"Processing: {idx}_{col}")

    var_dir = os.path.join(OUTPUT_DIR, f"{idx}_{col}")
    os.makedirs(var_dir, exist_ok=True)

    series = df[col]

    # RAW VALUES (WITH STATS)
    write_raw_with_stats(
        os.path.join(var_dir, f"{idx}_{col}_values.txt"),
        series
    )

    # FIRST DIFFERENCE
    diff = series.diff()
    write_series(
        os.path.join(var_dir, f"{idx}_{col}_diff.txt"),
        diff
    )

    # SECOND DIFFERENCE
    diff2 = diff.diff()
    write_series(
        os.path.join(var_dir, f"{idx}_{col}_diff2.txt"),
        diff2
    )

    # ROLLING MEAN (300)
    roll_mean = series.rolling(ROLLING_WINDOW, min_periods=1).mean()
    write_series(
        os.path.join(var_dir, f"{idx}_{col}_rollmean_300.txt"),
        roll_mean
    )

    # ROLLING VARIANCE (300)
    roll_var = series.rolling(ROLLING_WINDOW, min_periods=1).var()
    write_series(
        os.path.join(var_dir, f"{idx}_{col}_rollvar_300.txt"),
        roll_var
    )

    # AR RESIDUALS
    try:
        model = AutoReg(series, lags=AR_LAGS, old_names=False).fit()
        residuals = series - model.fittedvalues
        residuals = residuals.reindex(series.index)
    except Exception as e:
        print(f"AR failed for {col}: {e}")
        residuals = pd.Series(index=series.index, dtype=float)

    write_residuals_with_stats(
        os.path.join(var_dir, f"{idx}_{col}_residuals.txt"),
        residuals
    )

print("\nAll variables processed successfully.")
