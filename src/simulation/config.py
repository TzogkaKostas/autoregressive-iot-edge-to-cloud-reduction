import argparse
from typing import Optional

from .types import DataCol

# ==================== Simulation ====================
DATASET = "input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
DATASET_CROPPED = "input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv"
SIMULATION_USED_COLUMNS: list[str] = DataCol.get_columns()
# SIMULATION_USED_COLUMNS = [DataCol.DEPTH, DataCol.GROUNDSPEED, DataCol.WINDSPEED]
P_DEFAULT = 5
K_DEFAULT = 40
D_DEFAULT = 2.0
SEED = 42
LEARNING_RATE = "invscaling"
ETA0 = 1e-3
POWER_T = 0.5
RUN_DIR: Optional[str] = None
SIMULATIONS_DIR = "experiments"
RUN_LOG_FILENAME = "run.log"
CLOUD_FILENAME = "cloud.csv"
RUN_INFO_FILENAME = "run_info.json"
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
VIZ_PCA_DIMS = 2
VIZ_MAX_POINTS_STREAM = 25000
N_INIT = 20

VIZ_STYLE = "seaborn-v0_8"
VIZ_COLORS = [
	"red", "blue", "green", "black", "magenta",
	"orange", "cyan", "purple", "brown", "olive",
]

VIZ_STREAM_MARKER = "o"
VIZ_STREAM_SIZE = 10
VIZ_STREAM_ALPHA = 0.5

VIZ_CLOUD_MARKER = "x"
VIZ_CLOUD_SIZE = 150
VIZ_CLOUD_ALPHA = 0.99
VIZ_CLOUD_LINEWIDTHS = 1.4


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()

	parser.add_argument(
		"--dataset",
		default=DATASET,
	)
	parser.add_argument(
		"--fast",
		action="store_true",
		help="Use the cropped dataset for faster runs.",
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

	args = parser.parse_args()
	if args.fast:
		args.dataset = DATASET_CROPPED
	return args


def enable_reproducibility(seed: Optional[int] = None) -> None:
	import os
	import random
	import numpy as np

	if seed is None:
		seed = SEED
	random.seed(seed)
	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)
