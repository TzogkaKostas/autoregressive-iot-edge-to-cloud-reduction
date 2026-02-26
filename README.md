# MSc Thesis Simulation

Reducing Multivariate IoT Data for Cloud Storage using Autoregression − M.Sc. Thesis Fall 2025

- Implement an edge-to-cloud reduction scheme for multivariate IoT streams, buffering data at the edge and flushing
  to the cloud only when divergence is detected using autoregression (sklearn SGDRegressor) and CUSUM.

Simulation and evaluation pipeline for streaming data experiments used in an MSc thesis. The main entry points are:

- `run_simulation.py` runs a single simulation using `config/config.json` plus CLI overrides.
- `run_experiments.py` runs a Hydra sweep defined in `config/sweep.yaml` and writes a merged config to `config/tmp_config.json`.

**Repository Layout**
- `src/simulation/` core simulation pipeline.
- `src/evaluation/` clustering evaluation and metrics.
- `src/visualization/` clustering plots.
- `config/` base config and sweep config.
- `input_data/` datasets referenced by the default config.

**Requirements**
- Python 3.12
- uv
- WSL (Ubuntu recommended) or a Linux/macOS shell
- `curl`

**Setup (uv + Python 3.12)**
0. If `curl` is missing (common on fresh WSL), install it:
   `sudo apt-get update && sudo apt-get install -y curl`

1. Install uv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL -l
uv --version
```

2. Install Python 3.12 and create the virtual environment.

```bash
uv python install 3.12
uv venv --python 3.12
```

3. Install dependencies.

```bash
uv sync --dev
```

**Quickstart**
Run a single simulation with the default config:

```bash
uv run python run_simulation.py
```

Run a Hydra sweep using `config/sweep.yaml`:

```bash
uv run python run_experiments.py -m
```

**Configuration**
The default configuration lives in `config/config.json`. You can override values via CLI flags on `run_simulation.py`:

- `--config PATH` use a specific config file.
- `--dataset PATH` override the dataset path.
- `--fast` use `DATASET_CROPPED` from the config.
- `-p`, `--lags_p` override `LAGS_P`.
- `-k`, `--buffer_size_k` override `BUFFER_SIZE_K`.
- `-d`, `--threshold_d` override `THRESHOLD_D`.
- `--seed` override the random seed.
- `--debug` or `--no-debug` toggle debug logging.

Example override:

```bash
uv run python run_simulation.py -p 4 -k 40 -d 2.5 --seed 123
```

Hydra sweeps are controlled by `config/sweep.yaml`. Edit `hydra.sweeper.params` to set sweep grids or override at runtime:

```bash
uv run python run_experiments.py -m LAGS_P=4 BUFFER_SIZE_K=40 SCALING=true,false
```

**All Config Parameters (`config/config.json`)**
The table below describes every parameter available in the base config.

| Parameter | Default | Description |
| --- | --- | --- |
| `LAGS_P` | `5` | Autoregressive lag order (number of past steps used as input). |
| `BUFFER_SIZE_K` | `40` | Buffer size for edge storage before potential flush. Must be `> LAGS_P`. |
| `THRESHOLD_D` | `2.0` | Divergence threshold for triggering a cloud flush. |
| `SEED` | `42` | Random seed for reproducibility. |
| `LEARNING_RATE` | `"invscaling"` | SGD learning-rate schedule. |
| `ETA0` | `0.001` | Initial learning rate for SGD. |
| `POWER_T` | `0.5` | Exponent for `invscaling` learning rate. |
| `LOSS` | `"squared_error"` | SGD loss function. |
| `EPSILON` | `0.1` | Epsilon for insensitive loss (if applicable). |
| `PENALTY` | `"l2"` | Regularization penalty. |
| `ALPHA` | `0.0001` | Regularization strength. |
| `L1_RATIO` | `0.15` | Elastic-net mixing parameter (if `PENALTY="elasticnet"`). |
| `AVERAGE` | `false` | Whether to use averaged SGD weights. |
| `FIT_INTERCEPT` | `true` | Fit an intercept term in the regressor. |
| `SCALING` | `true` | Whether to scale inputs/targets during training and evaluation. |
| `DIVERGENCE_METRIC` | `"rmse"` | Metric used to detect divergence (`rmse` or `mae`). |
| `DATASET` | `"input_data/DATASET_CMA_CGM_NERVAL_5min.csv"` | Full dataset path. |
| `DATASET_CROPPED` | `"input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv"` | Smaller dataset used when `FAST` is enabled. |
| `SIMULATION_USED_COLUMNS` | `["DISPANCESLR","INCLINOMETERYMAX","INCLINOMETERYZC","GROUNDSPEED","DEPTH","INCLINOMETERXZC","MEPOWER","METORQUE","INCLINOMETERXMAX","TRANSVERSEGROUNDSPEED","WINDANGLE","WINDSPEED","MEFOFLOW","DEPTHOFFSET","INCLINOMETERYMIN","COMMANDEDRUDDERANGLE","VESSELHEAD","LATITUDE","MERPM","RUDDERANGLE","SPEEDKNOTS","LONGTITUDE","INCLINOMETERXMIN","GEFOTOTALVOLUME","GEFOFLOW","WATERSPEED","TRACKDEGREES","MEFOTOTALVOLUME","TOTALACCUMULATEDDISTANCE"]` | Columns included in the simulation stream. |
| `RUN_DIR` | `null` | Run output directory; populated at runtime. |
| `FAST` | `false` | Use the cropped dataset (`DATASET_CROPPED`). |
| `DEBUG` | `false` | Enable debug logging and extra diagnostics. |
| `SIMULATIONS_DIR` | `"../msc_thesis_experiments/experiments"` | Root directory where run outputs are written. |
| `RUN_LOG_FILENAME` | `"run.log"` | Log filename inside a run directory. |
| `CLOUD_FILENAME` | `"cloud.csv"` | Cloud data filename inside a run directory. |
| `RUN_INFO_FILENAME` | `"run_info.json"` | Run metadata filename inside a run directory. |
| `CONFIG_FILENAME` | `"config.json"` | Saved config filename inside a run directory. |
| `SUMMARY_FILENAME` | `"summary.csv"` | Aggregated results filename inside `SIMULATIONS_DIR`. |
| `DEBUG_DIMS_DEFAULT` | `6` | Number of dimensions printed in debug output. |
| `CLUSTER_K` | `4` | Default `k` for clustering visualizations. |
| `EVAL_K_MIN` | `2` | Minimum `k` tested in evaluation. |
| `EVAL_K_MAX` | `10` | Maximum `k` tested in evaluation. |
| `CLUSTERING_SCALING_EVAL` | `false` | Whether to scale data for evaluation clustering. |
| `CLUSTER_VIZ_DIRNAME` | `"cluster_plots"` | Subdirectory for clustering plots inside a run. |
| `CLUSTERING_SCALING_VIZ` | `false` | Whether to scale data for visualization clustering. |
| `VIZ_PCA_DIMS` | `2` | PCA dimensionality for plots. |
| `VIZ_MAX_POINTS_STREAM` | `25000` | Max stream points plotted (sampling cap). |
| `N_INIT` | `20` | Number of KMeans initializations. |
| `VIZ_STYLE` | `"seaborn-v0_8"` | Matplotlib style for plots. |
| `VIZ_COLORS` | `["red","blue","green","black","magenta","orange","cyan","purple","brown","olive"]` | Color palette for plotting. |
| `VIZ_STREAM_MARKER` | `"o"` | Marker style for stream points. |
| `VIZ_STREAM_SIZE` | `10` | Marker size for stream points. |
| `VIZ_STREAM_ALPHA` | `0.5` | Alpha for stream points. |
| `VIZ_CLOUD_MARKER` | `"x"` | Marker style for cloud points. |
| `VIZ_CLOUD_SIZE` | `150` | Marker size for cloud points. |
| `VIZ_CLOUD_ALPHA` | `0.99` | Alpha for cloud points. |
| `VIZ_CLOUD_LINEWIDTHS` | `1.4` | Line width for cloud markers. |

**Outputs**
Each run creates a timestamped directory under `SIMULATIONS_DIR` (default: `../msc_thesis_experiments/experiments`). A run directory contains:

- `run.log` log output.
- `cloud.csv` the stored cloud data.
- `run_info.json` metrics, git info, and run metadata.
- `config.json` the config used for that run.
- `cluster_plots/` visualization artifacts.

A rolling summary is appended to `SIMULATIONS_DIR/summary.csv`.

**Common Commands**
```bash
uv run python -V
uv run pytest
uv run ruff check .
uv run ruff format .
```

**Troubleshooting**
- `BUFFER_SIZE_K must be > LAGS_P`: increase `BUFFER_SIZE_K` or decrease `LAGS_P` in `config/config.json` or via CLI overrides.
- If output paths are missing, ensure `SIMULATIONS_DIR` is writable. It is outside the repo by default.

**Notes**
- `.venv/` is local to this project and should remain in `.gitignore`.
- uv manages Python versions per project, so you don’t need to replace system Python.
