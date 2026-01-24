#!/usr/bin/env python3
"""
clustering_analysis.py

Saves plots under:
	- data_analysis/clustering_stream
	- data_analysis/clustering_stream_vs_cloud

Modes:
	- stream : only original stream
	- both   : original stream + cloud (same cluster colors, different marker for cloud)

Defaults (as requested):
	- k = 4
	- scaling OFF by default (enable via --scaling)
	- pca_dims = 2
	- mode = stream
"""

import argparse
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


# ============================================================
# ----------------------- CONFIG (TOP) ------------------------
# ============================================================

# Correct paths (as in your previous code)
DATASET_PATH = "input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
CLOUD_PATH = "output_data/cloud.csv"

# Output roots
OUT_ROOT = "data_analysis"
OUT_DIR_STREAM = os.path.join(OUT_ROOT, "clustering_stream")
OUT_DIR_STREAM_VS_CLOUD = os.path.join(OUT_ROOT, "clustering_stream_vs_cloud")

# Repro / runtime
SEED = 42
MAX_POINTS_STREAM_PLOT = 20000	# subsample only stream for plotting clarity (cloud always all)
N_INIT = 20						# kmeans n_init

# Dimensionality reduction (default PCA)
REDUCTION_METHOD = "PCA"		# "PCA" or "SVD" (TruncatedSVD)
USED_COLUMNS: Optional[list[str]] = None	# None => all numeric columns (except TIMESTAMP)

# Visual styling (direct colors, direct markers)
COLOURS = [
	"red",
	"blue",
	"green",
	"black",
	"magenta",
	"orange",
	"cyan",
	"purple",
	"brown",
	"olive",
]
STREAM_MARKER = "o"
CLOUD_MARKER = "x"	# different marker, same colors by cluster

# Matplotlib style
PLOT_STYLE = "seaborn-v0_8"

# Defaults for filename logic (only include extra params if not default)
DEFAULT_K = 4
DEFAULT_PCA_DIMS = 2
DEFAULT_MODE = "stream"
DEFAULT_USE_SCALING = False
DEFAULT_REDUCTION_METHOD = "PCA"
DEFAULT_SEED = 42
DEFAULT_MAX_POINTS_STREAM_PLOT = 20000
DEFAULT_N_INIT = 20
DEFAULT_USED_COLUMNS = None
DEFAULT_STREAM_MARKER = "o"
DEFAULT_CLOUD_MARKER = "x"


# ============================================================
# -------------------------- CODE -----------------------------
# ============================================================

@dataclass(frozen=True)
class RunParams:
	k: int
	use_scaling: bool
	pca_dims: int
	mode: str


def parse_args() -> RunParams:
	parser = argparse.ArgumentParser()

	parser.add_argument(
		"--k",
		type=int,
		default=DEFAULT_K,
		help=f"Number of clusters (default: {DEFAULT_K}).",
	)
	parser.add_argument(
		"--pca_dims",
		type=int,
		choices=[2, 3],
		default=DEFAULT_PCA_DIMS,
		help=f"Projection dimensions for visualization (2 or 3). Default: {DEFAULT_PCA_DIMS}.",
	)
	parser.add_argument(
		"--mode",
		choices=["stream", "both"],
		default=DEFAULT_MODE,
		help=f'Default: "{DEFAULT_MODE}". Use "both" to plot stream vs cloud.',
	)

	# scaling boolean: exists or not
	parser.add_argument(
		"--scaling",
		action="store_true",
		help="Enable StandardScaler. Default is OFF.",
	)

	args = parser.parse_args()

	return RunParams(
		k=args.k,
		use_scaling=bool(args.scaling),
		pca_dims=args.pca_dims,
		mode=args.mode,
	)


def set_seed(seed: int) -> None:
	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
	os.makedirs(OUT_DIR_STREAM, exist_ok=True)
	os.makedirs(OUT_DIR_STREAM_VS_CLOUD, exist_ok=True)


def load_numeric_matrix(path: str, used_columns: Optional[list[str]]) -> tuple[np.ndarray, list[str]]:
	df = pd.read_csv(path)
	df.columns = df.columns.str.strip()

	if "TIMESTAMP" in df.columns:
		df = df.drop(columns=["TIMESTAMP"])

	if used_columns is not None:
		missing = [c for c in used_columns if c not in df.columns]
		if missing:
			raise ValueError(f"Missing columns in {path}: {missing}")
		df = df[used_columns]
	else:
		df = df.select_dtypes(include=[np.number])

	cols = list(df.columns)
	X = df.to_numpy()
	return X, cols


def get_colors(k: int) -> list[str]:
	if k <= len(COLOURS):
		return COLOURS[:k]
	return [COLOURS[i % len(COLOURS)] for i in range(k)]


def build_reducer(method: str, n_components: int, seed: int):
	m = (method or "PCA").strip().upper()
	if m == "PCA":
		return PCA(n_components=n_components, random_state=seed)
	if m in ("SVD", "TRUNCATEDSVD"):
		return TruncatedSVD(n_components=n_components, random_state=seed)
	raise ValueError(f"Unknown REDUCTION_METHOD={method}. Supported: PCA, SVD.")


def unique_plot_name(params: RunParams, prefix: str) -> str:
	"""
	Base filename format:
		<method>_<2d/3d>_<k>k_<scaling|no_scaling>.png

	Add extra tokens ONLY if params/config differ from defaults.
	Example (default-like):
		pca_2d_4k_no_scaling.png
	Example (non-default extra):
		pca_3d_6k_scaling_modeboth_seed7_max5000_ninit50.png
	"""
	method = (REDUCTION_METHOD or "PCA").strip().lower()
	dims = "2d" if params.pca_dims == 2 else "3d"
	k_token = f"{params.k}k"
	scale_token = "scaling" if params.use_scaling else "no_scaling"

	base = f"{method}_{dims}_{k_token}_{scale_token}"

	extras = []

	# Only include extras when they differ from defaults
	if params.mode != DEFAULT_MODE:
		extras.append(f"mode{params.mode}")

	if (REDUCTION_METHOD or "PCA") != DEFAULT_REDUCTION_METHOD:
		extras.append(f"red{(REDUCTION_METHOD or '').strip().lower()}")

	if USED_COLUMNS != DEFAULT_USED_COLUMNS:
		if USED_COLUMNS is None:
			extras.append("colsall")
		else:
			extras.append(f"cols{len(USED_COLUMNS)}")

	if SEED != DEFAULT_SEED:
		extras.append(f"seed{SEED}")

	if MAX_POINTS_STREAM_PLOT != DEFAULT_MAX_POINTS_STREAM_PLOT:
		extras.append(f"max{MAX_POINTS_STREAM_PLOT}")

	if N_INIT != DEFAULT_N_INIT:
		extras.append(f"ninit{N_INIT}")

	if STREAM_MARKER != DEFAULT_STREAM_MARKER:
		extras.append(f"smark{STREAM_MARKER}")

	if CLOUD_MARKER != DEFAULT_CLOUD_MARKER:
		extras.append(f"cmark{CLOUD_MARKER}")

	if prefix != "plot":
		extras.insert(0, prefix)

	if extras:
		return f"{base}_{'_'.join(extras)}.png"

	return f"{base}.png"


def maybe_subsample(X: np.ndarray, max_points: Optional[int], seed: int) -> np.ndarray:
	if max_points is None or X.shape[0] <= max_points:
		return X
	rng = np.random.RandomState(seed)
	idx = rng.choice(X.shape[0], size=max_points, replace=False)
	return X[idx]


def scale_features(
	X_stream: np.ndarray,
	X_cloud: Optional[np.ndarray],
	use_scaling: bool,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
	if not use_scaling:
		return X_stream, X_cloud
	scaler = StandardScaler()
	scaler.fit(X_stream)
	Xs = scaler.transform(X_stream)
	Xc = scaler.transform(X_cloud) if X_cloud is not None else None
	return Xs, Xc


def plot_stream_only(
	Zs: np.ndarray,
	labels_stream: np.ndarray,
	params: RunParams,
	out_path: str,
) -> None:
	plt.style.use(PLOT_STYLE)
	colors = get_colors(params.k)

	if params.pca_dims == 2:
		fig = plt.figure(figsize=(12, 7))
		for cl in range(params.k):
			mask = labels_stream == cl
			if np.any(mask):
				plt.scatter(
					Zs[mask, 0],
					Zs[mask, 1],
					c=colors[cl],
					s=10,
					alpha=0.70,
					marker=STREAM_MARKER,
					label=f"Cluster {cl}",
				)
		plt.title(f"Stream clustering ({REDUCTION_METHOD} {params.pca_dims}D) | K={params.k}")
		plt.xlabel("Comp 1")
		plt.ylabel("Comp 2")
		plt.grid(True)
		plt.legend(loc="best", fontsize=9, frameon=True)

		plt.tight_layout()
		plt.savefig(out_path, dpi=150)
		plt.close(fig)
		return

	fig = plt.figure(figsize=(12, 8))
	ax = fig.add_subplot(111, projection="3d")
	for cl in range(params.k):
		mask = labels_stream == cl
		if np.any(mask):
			ax.scatter(
				Zs[mask, 0],
				Zs[mask, 1],
				Zs[mask, 2],
				c=colors[cl],
				s=10,
				alpha=0.70,
				marker=STREAM_MARKER,
				label=f"Cluster {cl}",
			)
	ax.set_title(f"Stream clustering ({REDUCTION_METHOD} {params.pca_dims}D) | K={params.k}")
	ax.set_xlabel("Comp 1")
	ax.set_ylabel("Comp 2")
	ax.set_zlabel("Comp 3")
	ax.legend(loc="best", fontsize=9, frameon=True)

	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close(fig)


def plot_stream_vs_cloud(
	Zs: np.ndarray,
	labels_stream: np.ndarray,
	Zc: np.ndarray,
	labels_cloud: np.ndarray,
	params: RunParams,
	out_path: str,
) -> None:
	plt.style.use(PLOT_STYLE)
	colors = get_colors(params.k)

	if params.pca_dims == 2:
		fig = plt.figure(figsize=(12, 7))

		for cl in range(params.k):
			mask = labels_stream == cl
			if np.any(mask):
				plt.scatter(
					Zs[mask, 0],
					Zs[mask, 1],
					c=colors[cl],
					s=8,
					alpha=0.15,
					marker=STREAM_MARKER,
					label=f"Stream cl {cl}",
				)

		for cl in range(params.k):
			mask = labels_cloud == cl
			if np.any(mask):
				plt.scatter(
					Zc[mask, 0],
					Zc[mask, 1],
					c=colors[cl],
					s=55,
					alpha=0.95,
					marker=CLOUD_MARKER,
					linewidths=1.6,
					label=f"Cloud cl {cl}",
				)

		plt.title(f"Stream vs Cloud ({REDUCTION_METHOD} {params.pca_dims}D) | K={params.k}")
		plt.xlabel("Comp 1")
		plt.ylabel("Comp 2")
		plt.grid(True)

		handles, labels = plt.gca().get_legend_handles_labels()
		seen = set()
		h2, l2 = [], []
		for h, lab in zip(handles, labels):
			if lab not in seen:
				seen.add(lab)
				h2.append(h)
				l2.append(lab)
		plt.legend(h2, l2, loc="best", fontsize=8, frameon=True)

		plt.tight_layout()
		plt.savefig(out_path, dpi=150)
		plt.close(fig)
		return

	fig = plt.figure(figsize=(12, 8))
	ax = fig.add_subplot(111, projection="3d")

	for cl in range(params.k):
		mask = labels_stream == cl
		if np.any(mask):
			ax.scatter(
				Zs[mask, 0],
				Zs[mask, 1],
				Zs[mask, 2],
				c=colors[cl],
				s=8,
				alpha=0.15,
				marker=STREAM_MARKER,
				label=f"Stream cl {cl}",
			)

	for cl in range(params.k):
		mask = labels_cloud == cl
		if np.any(mask):
			ax.scatter(
				Zc[mask, 0],
				Zc[mask, 1],
				Zc[mask, 2],
				c=colors[cl],
				s=55,
				alpha=0.95,
				marker=CLOUD_MARKER,
				label=f"Cloud cl {cl}",
			)

	ax.set_title(f"Stream vs Cloud ({REDUCTION_METHOD} {params.pca_dims}D) | K={params.k}")
	ax.set_xlabel("Comp 1")
	ax.set_ylabel("Comp 2")
	ax.set_zlabel("Comp 3")

	handles, labels = ax.get_legend_handles_labels()
	seen = set()
	h2, l2 = [], []
	for h, lab in zip(handles, labels):
		if lab not in seen:
			seen.add(lab)
			h2.append(h)
			l2.append(lab)
	ax.legend(h2, l2, loc="best", fontsize=8, frameon=True)

	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close(fig)


def main() -> None:
	params = parse_args()
	set_seed(SEED)
	ensure_dirs()

	X_stream_raw, cols_stream = load_numeric_matrix(DATASET_PATH, USED_COLUMNS)
	print(f"[info] Stream shape: {X_stream_raw.shape}")

	X_cloud_raw = None
	cols_cloud = None
	if params.mode == "both":
		X_cloud_raw, cols_cloud = load_numeric_matrix(CLOUD_PATH, USED_COLUMNS)
		print(f"[info] Cloud shape:  {X_cloud_raw.shape}")
		if cols_cloud != cols_stream:
			raise ValueError(
				"Stream and cloud columns do not match.\n"
				"Make sure cloud.csv was generated with the same variables/order."
			)

	# Scale (fit on stream; apply to both)
	X_stream_s, X_cloud_s = scale_features(X_stream_raw, X_cloud_raw, params.use_scaling)

	# Subsample stream for plotting+clustering
	Xs_plot = maybe_subsample(X_stream_s, MAX_POINTS_STREAM_PLOT, SEED)

	# KMeans fit on stream plot
	kmeans = KMeans(n_clusters=params.k, n_init=N_INIT, random_state=SEED)
	labels_stream = kmeans.fit_predict(Xs_plot)

	# Reduce fit on stream plot, transform both
	reducer = build_reducer(REDUCTION_METHOD, params.pca_dims, SEED)
	Zs = reducer.fit_transform(Xs_plot)

	if params.mode == "stream":
		out_name = unique_plot_name(params, prefix="plot")
		out_path = os.path.join(OUT_DIR_STREAM, out_name)
		plot_stream_only(Zs, labels_stream, params, out_path)
		print(f"[ok] Saved: {out_path}")
		print(f"[hint] Open from WSL: explorer.exe {OUT_DIR_STREAM}")
		return

	# both
	if X_cloud_s is None:
		raise RuntimeError("Internal error: X_cloud_s is None in mode=both.")

	Zc = reducer.transform(X_cloud_s)
	labels_cloud = kmeans.predict(X_cloud_s)

	out_name = unique_plot_name(params, prefix="plot")
	out_path = os.path.join(OUT_DIR_STREAM_VS_CLOUD, out_name)
	plot_stream_vs_cloud(Zs, labels_stream, Zc, labels_cloud, params, out_path)

	print(f"[ok] Saved: {out_path}")
	print(f"[hint] Open from WSL: explorer.exe {OUT_DIR_STREAM_VS_CLOUD}")


if __name__ == "__main__":
	main()
