import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


TARGET_COLUMN = ["DISPANCESLR"] # plot variables
# TARGET_COLUMN = None   # save all plots to files
data_path = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"

df = pd.read_csv(
    data_path,
    index_col=-1,
    parse_dates=[-1],
    dayfirst=False
)

df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

rolling_window = 300 # ~1 day (5-min data)
max_points = df.shape[0]
output_dir = "variable_plots"


# ======================================================
# ---- Prepare output directory if needed ----
# ======================================================
if TARGET_COLUMN is None:
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving plots to folder: {output_dir}")


# ======================================================
# ---- Select variables ----
# ======================================================
if TARGET_COLUMN is None:
    columns_to_process = df.columns
else:
    columns_to_process = TARGET_COLUMN


# ======================================================
# ---- Plotting ----
# ======================================================
plt.style.use("seaborn-v0_8")

for idx, col in enumerate(columns_to_process):

    print("\n===================================")
    print(f"Processing variable: {col}")
    print("===================================")

    series = df[col].iloc[:max_points]

    rolling_mean = series.rolling(
        window=rolling_window,
        min_periods=1
    ).mean()

    rolling_var = series.rolling(
        window=rolling_window,
        min_periods=1
    ).var()

    # ==================================================
    # ---- Create separate subplots ----
    # ==================================================
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(14, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    # ---- Top: Raw + rolling mean ----
    ax1.plot(series.index, series.values, label="Raw", alpha=0.6)
    ax1.plot(
        rolling_mean.index,
        rolling_mean.values,
        label=f"Rolling Mean ({rolling_window})",
        linewidth=2
    )

    ax1.set_ylabel(col)
    ax1.set_yscale("symlog", linthresh=1e-3)
    ax1.legend(loc="upper left")
    ax1.grid(True)

    # ---- Bottom: Rolling variance ----
    ax2.plot(
        rolling_var.index,
        rolling_var.values,
        label=f"Rolling Variance ({rolling_window})",
        linestyle="--",
        color="tab:red"
    )

    ax2.set_ylabel("Variance")
    # ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper left")
    ax2.grid(True)

    ax2.set_xlabel("Time")

    plt.suptitle(f"{col} — Value and Rolling Mean", y=0.95)
    plt.tight_layout()

    # ==================================================
    # ---- SAVE or SHOW ----
    # ==================================================
    if TARGET_COLUMN is None:
        filename = os.path.join(output_dir, f"{idx}_{col}.png")
        plt.savefig(filename, dpi=150)
        plt.close(fig)
        print(f"Saved: {filename}")
    else:
        plt.show(block=False)
        input("Press ENTER to close this plot...")
        plt.close(fig)

print("\nDone.")
