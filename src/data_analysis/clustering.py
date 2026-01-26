import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--dataset",
		default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
		help="Path to the original stream CSV.",
	)
	parser.add_argument(
		"--cloud",
		default="output_data/cloud.csv",
		help="Path to the cloud CSV produced by your simulation.",
	)
	parser.add_argument(
		"--k",
		type=int,
		default=5,
		help="Number of clusters for KMeans (default 5).",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Random seed for reproducibility.",
	)
	parser.add_argument(
		"--max_points",
		type=int,
		default=20000,
		help="Max number of original stream points to plot (subsample for speed/clarity).",
	)
	parser.add_argument(
		"--out_dir",
		default="output_data/clustering",
		help="Directory to save plots.",
	)
	parser.add_argument(
		"--no_scale",
		action="store_true",
		help="If set, do NOT scale features (usually not recommended).",
	)
	parser.add_argument(
		"--pca_dims",
		type=int,
		default=2,
		choices=[2, 3],
		help="PCA dimensions for visualization: 2 or 3.",
	)
	return parser.parse_args()


def load_numeric_matrix(path: str, timestamp_col: str = "TIMESTAMP") -> np.ndarray:
	"""
	Loads CSV, strips column names, drops TIMESTAMP if present, keeps numeric columns.
	Returns numpy array.
	"""
	df = pd.read_csv(path)
	df.columns = df.columns.str.strip()

	if timestamp_col in df.columns:
		df = df.drop(columns=[timestamp_col])

	df = df.select_dtypes(include=[np.number])
	return df.to_numpy()


def get_direct_colors(k: int) -> list[str]:
	# High-contrast fixed colors. Extend if you increase k beyond 10.
	base = [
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
	if k <= len(base):
		return base[:k]
	return [base[i % len(base)] for i in range(k)]


def plot_full_vs_cloud(
	dataset_path: str,
	cloud_path: str,
	k: int = 5,
	seed: int = 42,
	max_points: int = 20000,
	out_dir: str = "output_data/clustering",
	no_scale: bool = False,
	pca_dims: int = 2,
) -> dict[str, str]:
	if pca_dims not in (2, 3):
		raise ValueError("pca_dims must be 2 or 3.")

	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)

	X_full = load_numeric_matrix(dataset_path, timestamp_col="TIMESTAMP")
	X_cloud = load_numeric_matrix(cloud_path, timestamp_col="TIMESTAMP")

	print("Original stream shape:", X_full.shape)
	print("Cloud shape:", X_cloud.shape)

	if X_full.shape[1] != X_cloud.shape[1]:
		raise ValueError(
			f"Dim mismatch: stream has {X_full.shape[1]} features, cloud has {X_cloud.shape[1]} features. "
			"Ensure both files contain the same variables (same column set/order)."
		)

	# Scale (fit on FULL; apply to both)
	if no_scale:
		X_full_s = X_full
		X_cloud_s = X_cloud
		print("Scaling: OFF")
	else:
		scaler = StandardScaler()
		scaler.fit(X_full)
		X_full_s = scaler.transform(X_full)
		X_cloud_s = scaler.transform(X_cloud)
		print("Scaling: ON (StandardScaler fit on FULL)")

	# Subsample FULL for plotting (deterministic)
	rng = np.random.RandomState(seed)
	if X_full_s.shape[0] > max_points:
		idx = rng.choice(X_full_s.shape[0], size=max_points, replace=False)
		X_full_plot = X_full_s[idx]
	else:
		X_full_plot = X_full_s

	# Fit KMeans on FULL (reference), assign labels to both
	kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed)
	labels_full_plot = kmeans.fit_predict(X_full_plot)
	labels_cloud = kmeans.predict(X_cloud_s)

	# PCA fit on FULL plot, transform both
	pca = PCA(n_components=pca_dims, random_state=seed)
	Z_full = pca.fit_transform(X_full_plot)
	Z_cloud = pca.transform(X_cloud_s)

	os.makedirs(out_dir, exist_ok=True)
	plt.style.use("seaborn-v0_8")
	colors = get_direct_colors(k)

	# Markers:
	# - FULL: circle 'o'
	# - CLOUD: cross 'x' (same color as its cluster)
	full_marker = "o"
	cloud_marker = "x"

	if pca_dims == 2:
		fig = plt.figure(figsize=(12, 7))

		for cl in range(k):
			mask_full = (labels_full_plot == cl)
			if np.any(mask_full):
				plt.scatter(
					Z_full[mask_full, 0],
					Z_full[mask_full, 1],
					c=colors[cl],
					s=10,
					alpha=0.5,
					marker=full_marker,
					label=f"FULL cluster {cl}",
				)

			mask_cloud = (labels_cloud == cl)
			if np.any(mask_cloud):
				plt.scatter(
					Z_cloud[mask_cloud, 0],
					Z_cloud[mask_cloud, 1],
					c=colors[cl],
					s=150,
					alpha=0.99,
					marker=cloud_marker,
					linewidths=1.4,
					label=f"CLOUD cluster {cl}",
				)

		plt.title(f"FULL vs CLOUD clusters in PCA-2D | K={k}")
		plt.xlabel("PC1")
		plt.ylabel("PC2")
		plt.grid(True)

		# Avoid legend explosion: show one legend entry per cluster for FULL+CLOUD
		handles, labels = plt.gca().get_legend_handles_labels()
		seen = set()
		new_handles = []
		new_labels = []
		for h, lab in zip(handles, labels):
			if lab not in seen:
				seen.add(lab)
				new_handles.append(h)
				new_labels.append(lab)
		plt.legend(new_handles, new_labels, loc="best", fontsize=9, frameon=True)

		full_vs_cloud_path = os.path.join(out_dir, f"full_stream_vs_cloud_pca2d_k{k}.png")
		plt.tight_layout()
		plt.savefig(full_vs_cloud_path, dpi=150)
		plt.close(fig)

		fig = plt.figure(figsize=(12, 7))
		for cl in range(k):
			mask_cloud = (labels_cloud == cl)
			if np.any(mask_cloud):
				plt.scatter(
					Z_cloud[mask_cloud, 0],
					Z_cloud[mask_cloud, 1],
					c=colors[cl],
					s=150,
					alpha=0.99,
					marker=cloud_marker,
					linewidths=1.4,
					label=f"CLOUD cluster {cl}",
				)

		plt.title(f"CLOUD clusters in PCA-2D | K={k}")
		plt.xlabel("PC1")
		plt.ylabel("PC2")
		plt.grid(True)
		plt.legend(loc="best", fontsize=9, frameon=True)

		cloud_only_path = os.path.join(out_dir, f"cloud_pca2d_k{k}.png")
		plt.tight_layout()
		plt.savefig(cloud_only_path, dpi=150)
		plt.close(fig)

	else:
		fig = plt.figure(figsize=(12, 8))
		ax = fig.add_subplot(111, projection="3d")

		for cl in range(k):
			mask_full = (labels_full_plot == cl)
			if np.any(mask_full):
				ax.scatter(
					Z_full[mask_full, 0],
					Z_full[mask_full, 1],
					Z_full[mask_full, 2],
					c=colors[cl],
					s=10,
					alpha=0.18,
					marker=full_marker,
					label=f"FULL cluster {cl}",
				)

			mask_cloud = (labels_cloud == cl)
			if np.any(mask_cloud):
				ax.scatter(
					Z_cloud[mask_cloud, 0],
					Z_cloud[mask_cloud, 1],
					Z_cloud[mask_cloud, 2],
					c=colors[cl],
					s=55,
					alpha=0.95,
					marker=cloud_marker,
					label=f"CLOUD cluster {cl}",
				)

		ax.set_title(f"FULL vs CLOUD clusters in PCA-3D | K={k}")
		ax.set_xlabel("PC1")
		ax.set_ylabel("PC2")
		ax.set_zlabel("PC3")

		handles, labels = ax.get_legend_handles_labels()
		seen = set()
		new_handles = []
		new_labels = []
		for h, lab in zip(handles, labels):
			if lab not in seen:
				seen.add(lab)
				new_handles.append(h)
				new_labels.append(lab)
		ax.legend(new_handles, new_labels, loc="best", fontsize=9, frameon=True)

		full_vs_cloud_path = os.path.join(out_dir, f"full_stream_vs_cloud_pca3d_k{k}.png")
		plt.tight_layout()
		plt.savefig(full_vs_cloud_path, dpi=150)
		plt.close(fig)

		fig = plt.figure(figsize=(12, 8))
		ax = fig.add_subplot(111, projection="3d")

		for cl in range(k):
			mask_cloud = (labels_cloud == cl)
			if np.any(mask_cloud):
				ax.scatter(
					Z_cloud[mask_cloud, 0],
					Z_cloud[mask_cloud, 1],
					Z_cloud[mask_cloud, 2],
					c=colors[cl],
					s=55,
					alpha=0.95,
					marker=cloud_marker,
					label=f"CLOUD cluster {cl}",
				)

		ax.set_title(f"CLOUD clusters in PCA-3D | K={k}")
		ax.set_xlabel("PC1")
		ax.set_ylabel("PC2")
		ax.set_zlabel("PC3")

		ax.legend(loc="best", fontsize=9, frameon=True)

		cloud_only_path = os.path.join(out_dir, f"cloud_pca3d_k{k}.png")
		plt.tight_layout()
		plt.savefig(cloud_only_path, dpi=150)
		plt.close(fig)

	print("Saved:", full_vs_cloud_path)
	print("Saved:", cloud_only_path)
	print("Open in Windows from WSL with:")
	print(f"  explorer.exe {out_dir}")
	return {
		"full_stream_vs_cloud": full_vs_cloud_path,
		"cloud_only": cloud_only_path,
	}


def main() -> None:
	args = parse_args()
	plot_full_vs_cloud(
		dataset_path=args.dataset,
		cloud_path=args.cloud,
		k=args.k,
		seed=args.seed,
		max_points=args.max_points,
		out_dir=args.out_dir,
		no_scale=args.no_scale,
		pca_dims=args.pca_dims,
	)


if __name__ == "__main__":
	main()
