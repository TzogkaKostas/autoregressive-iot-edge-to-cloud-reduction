from typing import Optional

# Simulation
SIMULATIONS_ROOT_DIR = "experiments"
SEED = 42
CLOUD_FILENAME = "cloud.csv"
METRICS_FILENAME = "metrics.json"
SUMMARY_FILENAME = "summary.csv"
CONFIG_FILENAME = "config.json"
RUN_DIR: Optional[str] = None
DEBUG_DIMS_DEFAULT = 6

# Evaluation
EVAL_K_DEFAULT = 4
EVAL_K_MIN_DEFAULT = 2
EVAL_K_MAX_DEFAULT = 12
CLUSTER_SCALE_EVAL = True

# Cluster visualization
CLUSTER_VIZ_DIRNAME = "cluster_visualization"
VIZ_K_DEFAULT = 4
N_INIT = 20
VIZ_MAX_POINTS_STREAM = 20000
VIZ_COLORS = [
	"red", "blue", "green", "black", "magenta",
	"orange", "cyan", "purple", "brown", "olive",
]
VIZ_STREAM_MARKER = "o"
VIZ_CLOUD_MARKER = "x"
VIZ_STYLE = "seaborn-v0_8"
VIZ_REDUCTION_METHOD = "PCA"  # "PCA" or "SVD"
VIZ_USED_COLUMNS: Optional[list[str]] = None
CLUSTER_SCALE_VIZ = True
