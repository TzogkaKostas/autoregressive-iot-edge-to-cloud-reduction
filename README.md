# Edge-to-Cloud Reduction of Multivariate IoT Streams via Autoregression

This repository contains a simulation of an edge-to-cloud reduction scheme for multivariate IoT streams. A buffer at the edge maintains synopses of the stream. An autoregressive model is used to detect divergence between the stream and the buffer. When the divergence exceeds a threshold, the buffer is flushed to the cloud.

## Entry points

- [`run_simulation.py`](run_simulation.py): run a single simulation using [config/config.json](config/config.json).
- [`run_experiments.py`](run_experiments.py): run Hydra multiruns using sweeps defined in [config/sweep.yaml](config/sweep.yaml).

## Repository layout

- `src/simulation/`: the core of the simulation (config/data loading/saving, simulation, model etc).
- `src/evaluation/`: evaluation using clustering.
- `src/visualization/`: cluster plotting for visualization.
- `src/data_analysis/`: tools for data analysis (variable plotting, ADF/KPSS stationarity tests, variable statistics).
- `config/`: default config ([`config.json`](config/config.json)) and experiment sweeps ([`sweep.yaml`](config/sweep.yaml)).
- `data_analysis/`: generated data analysis outputs.
- `input_data/`: contains the dataset used for the simulation.

## Setup

1. Install uv.

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   exec $SHELL -l
   uv --version
   ```

2. Install Python 3.12.

   ```bash
   uv python install 3.12
   ```

3. Create a virtual environment.

   ```bash
   uv venv --python 3.12
   ```

4. Install dependencies ([pyproject.toml](pyproject.toml)).

   ```bash
   uv sync --dev
   ```

## Run a simulation ([`run_simulation.py`](run_simulation.py))

Edit [`config/config.json`](config/config.json) and run:

```bash
uv run python run_simulation.py
```

You can also override a subset of parameters via CLI arguments:

```bash
uv run python run_simulation.py --fast -p 4 -k 40 -d 1.5 --seed 42
```

References: [Configuration reference](#configuration-reference) and [CLI arguments](#cli-arguments).

## Run experiments ([`run_experiments.py`](run_experiments.py))

Experiments are run by Hydra via parameter sweeps defined in [`config/sweep.yaml`](config/sweep.yaml). You can either edit [`config/sweep.yaml`](config/sweep.yaml) and run a multirun or pass sweep overrides via CLI arguments.

Edit [`config/sweep.yaml`](config/sweep.yaml)) and run:

```bash
uv run python run_experiments.py -m
```

Run using CLI arguments:

```bash
uv run python run_experiments.py -m LAGS_P='4,10,20' BUFFER_SIZE_K='10,20,40' THRESHOLD_D='1.0,2.0,3.0' ETA0='0.0005,0.001,0.01' CLUSTER_K='3,4,5' LEARNING_RATE='invscaling,adaptive'
```

## Outputs

Each simulation creates a timestamped directory under `SIMULATIONS_DIR`.

Each run directory contains:

- `config.json`: configuration used for the run.
- `run.log`: simulation log.
- `run_info.json`: simulation run results (evaluation results, simulation stats, model hyperparameters etc).
- `cluster_plots/`: clustering plots (only-cloud clusters and stream-cloud clusters comparison).
- `cloud.csv`: data flushed to the cloud from.

For each simulation run, a summary is appended to `SIMULATIONS_DIR/summary.csv`.

## Appendix

### Configuration reference

The table below contains the most commonly tuned parameters. For the full configuration, see [`config/config.json`](config/config.json).

<details>
<summary>Configuration Table</summary>

| Parameter | Description | Default |
| --- | --- | --- |
| `LAGS_P` | Autoregressive lag order (number of past data points used as input) | `5` |
| `BUFFER_SIZE_K` | Buffer size | `40` |
| `THRESHOLD_D` | Divergence threshold | `2.0` |
| `SEED` | Random seed for reproducibility | `42` |
| `LEARNING_RATE` | SGD learning-rate schedule | `"invscaling"` |
| `ETA0` | Initial learning rate for SGD | `0.001` |
| `SCALING` | Whether data is scaled during training/prediction | `true` |
| `SIMULATION_USED_COLUMNS` | Variables (csv columns) used | See [`config/config.json`](config/config.json). |
| `DEBUG` | Debug logging | `false` |
| `CLUSTER_K` | `k` for clustering | `4` |

</details>

### CLI arguments

[`run_simulation.py`](run_simulation.py):

- `--config PATH`: use a specific config file (default: [`config/config.json`](config/config.json)).
- `--dataset PATH`: override dataset path (default: [`input_data/DATASET_CMA_CGM_NERVAL_5min.csv`](input_data/DATASET_CMA_CGM_NERVAL_5min.csv)).
- `--fast`: use `DATASET_CROPPED` from the config (default: `false`).
- `-p`, `--lags_p`: override `LAGS_P` (default: `5`).
- `-k`, `--buffer_size_k`: override `BUFFER_SIZE_K` (default: `40`).
- `-d`, `--threshold_d`: override `THRESHOLD_D` (default: `2.0`).
- `--seed`: override `SEED` (default: `42`).
- `--debug` / `--no-debug`: toggle debug logging (default: `false`).
