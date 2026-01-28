import argparse
from typing import Optional

from .types import DataCol

# ==================== Simulation ====================
DATASET_DEFAULT = "input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
# DATASET_DEFAULT = "input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv"
SIMULATION_USED_COLUMNS: list[str] = DataCol.get_columns()
# SIMULATION_USED_COLUMNS = [DataCol.DEPTH, DataCol.GROUNDSPEED, DataCol.WINDSPEED]
P_DEFAULT = 5
K_DEFAULT = 40
D_DEFAULT = 2.0
SEED = 42
RUN_DIR: Optional[str] = None
SIMULATIONS_DIR = "experiments"
RUN_LOG_FILENAME = "run.log"
CLOUD_FILENAME = "cloud.csv"
METRICS_FILENAME = "metrics.json"
CONFIG_FILENAME = "config.json"
SUMMARY_FILENAME = "summary.csv"
DEBUG_DIMS_DEFAULT = 6

# ==================== Evaluation ====================
CLUSTER_K = 4
EVAL_K_MIN = 2
EVAL_K_MAX = 10
CLUSTERING_SCALING_EVAL = False

# ==================== Visualization ====================
CLUSTER_VIZ_DIRNAME = "cluster_plots"
CLUSTERING_SCALING_VIZ = CLUSTERING_SCALING_EVAL
VIZ_PCA_DIMS = 3
VIZ_MAX_POINTS_STREAM = 25000
N_INIT = 20

VIZ_COLORS = [
	"red", "blue", "green", "black", "magenta",
	"orange", "cyan", "purple", "brown", "olive",
]
VIZ_STREAM_MARKER = "o"
VIZ_CLOUD_MARKER = "x"
VIZ_STYLE = "seaborn-v0_8"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()

	parser.add_argument(
		"--dataset",
		default=DATASET_DEFAULT,
	)

	parser.add_argument(
		"-p",
		"--lags_p",
		dest="p",
		type=int,
		default=P_DEFAULT,
	)

	parser.add_argument(
		"-k",
		"--buffer_size_k",
		dest="k",
		type=int,
		default=K_DEFAULT,
	)

	parser.add_argument(
		"-d",
		"--threshold_d",
		dest="d",
		type=float,
		default=D_DEFAULT,
	)

	parser.add_argument(
		"--debug",
		action="store_true",
		help="Enable debug logging.",
	)

	return parser.parse_args()


def enable_reproducibility(seed: Optional[int] = None) -> None:
	import os
	import random
	import numpy as np

	if seed is None:
		seed = SEED
	random.seed(seed)
	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)
