from typing import Optional

SIMULATIONS_ROOT_DEFAULT = "experiments"
DEBUG_DIMS_DEFAULT = 6
EVAL_K_MIN_DEFAULT = 2
EVAL_K_MAX_DEFAULT = 12
VIZ_K_DEFAULT = 4
N_INIT = 20

# clustering.py-style visualization config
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

VIZ_DIRNAME = "data_analysis"
VIZ_SUBDIR_STREAM = "clustering_stream"
VIZ_SUBDIR_STREAM_VS_CLOUD = "clustering_stream_vs_cloud"
VIZ_SUBDIR_CLUSTERING = "clustering"
