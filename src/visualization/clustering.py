import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from simulation import config as sim_config
from simulation.logging import logger


def create_axes(pca_dims: int) -> tuple[plt.Figure, plt.Axes]:
	if pca_dims == 2:
		fig, ax = plt.subplots(figsize=(12, 7))
		return fig, ax
	fig = plt.figure(figsize=(12, 8))
	ax = fig.add_subplot(111, projection="3d")
	return fig, ax


def set_axes_labels(ax: plt.Axes, pca_dims: int) -> None:
	ax.set_xlabel("PC1")
	ax.set_ylabel("PC2")
	if pca_dims == 3:
		ax.set_zlabel("PC3")


def dedupe_legend(ax: plt.Axes) -> None:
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


def scatter_clusters(
	ax: plt.Axes,
	Z: np.ndarray,
	labels: np.ndarray,
	colors: list[str],
	marker: str,
	size: int,
	alpha: float,
	label_prefix: str,
	pca_dims: int,
	linewidths: float | None = None,
) -> None:
	for cl in range(len(colors)):
		mask = labels == cl
		if not np.any(mask):
			continue
		if pca_dims == 2:
			ax.scatter(
				Z[mask, 0],
				Z[mask, 1],
				c=colors[cl],
				s=size,
				alpha=alpha,
				marker=marker,
				label=f"{label_prefix} cluster {cl}",
				linewidths=linewidths,
			)
		else:
			ax.scatter(
				Z[mask, 0],
				Z[mask, 1],
				Z[mask, 2],
				c=colors[cl],
				s=size,
				alpha=alpha,
				marker=marker,
				label=f"{label_prefix} cluster {cl}",
				linewidths=linewidths,
			)


def save_plot(fig: plt.Figure, path: str) -> None:
	plt.tight_layout()
	plt.savefig(path, dpi=150)
	plt.close(fig)


def get_colors(k: int) -> list[str]:
	base = list(sim_config.VIZ_COLORS)
	if not base:
		return ["black"] * k
	if k <= len(base):
		return base[:k]
	return [base[i % len(base)] for i in range(k)]


def plot_stream_cloud_clusters_comparison(
	Z_stream: np.ndarray,
	labels_stream: np.ndarray,
	Z_cloud: np.ndarray,
	labels_cloud: np.ndarray,
	colors: list[str],
	pca_dims: int,
	k: int,
	out_path: str,
) -> None:
	cloud_size = 150 if pca_dims == 2 else 55
	cloud_alpha = 0.99 if pca_dims == 2 else 0.95
	cloud_linewidths = 1.4 if pca_dims == 2 else None

	fig, ax = create_axes(pca_dims)
	scatter_clusters(
		ax,
		Z_stream,
		labels_stream,
		colors,
		sim_config.VIZ_STREAM_MARKER,
		10,
		0.5,
		"STREAM",
		pca_dims,
	)
	scatter_clusters(
		ax,
		Z_cloud,
		labels_cloud,
		colors,
		sim_config.VIZ_CLOUD_MARKER,
		cloud_size,
		cloud_alpha,
		"CLOUD",
		pca_dims,
		cloud_linewidths,
	)
	ax.set_title(f"Stream and Cloud Clusters in PCA-{pca_dims}D | K={k}")
	set_axes_labels(ax, pca_dims)
	ax.grid(True)
	dedupe_legend(ax)
	save_plot(fig, out_path)


def plot_cloud_clusters(
	Z_cloud: np.ndarray,
	labels_cloud: np.ndarray,
	colors: list[str],
	pca_dims: int,
	k: int,
	out_path: str,
) -> None:
	cloud_size = 150 if pca_dims == 2 else 55
	cloud_alpha = 0.99 if pca_dims == 2 else 0.95
	cloud_linewidths = 1.4 if pca_dims == 2 else None

	fig, ax = create_axes(pca_dims)
	scatter_clusters(
		ax,
		Z_cloud,
		labels_cloud,
		colors,
		sim_config.VIZ_CLOUD_MARKER,
		cloud_size,
		cloud_alpha,
		"CLOUD",
		pca_dims,
		cloud_linewidths,
	)
	ax.set_title(f"CLOUD clusters in PCA-{pca_dims}D | K={k}")
	set_axes_labels(ax, pca_dims)
	ax.grid(True)
	ax.legend(loc="best", fontsize=9, frameon=True)
	save_plot(fig, out_path)


def create_clustering_plots(
	stream: np.ndarray,
	cloud: np.ndarray,
) -> dict[str, str]:
	k = sim_config.CLUSTER_K
	pca_dims = sim_config.VIZ_PCA_DIMS
	out_dir = os.path.join(sim_config.RUN_DIR, sim_config.CLUSTER_VIZ_DIRNAME)

	logger.info(f"Starting clustering visualization in {out_dir}")

	if sim_config.CLUSTERING_SCALING_VIZ:
		logger.debug("Data scaling: on")
		scaler = StandardScaler()
		scaler.fit(stream)
		stream = scaler.transform(stream)
		cloud = scaler.transform(cloud)

	kmeans = KMeans(n_clusters=k, n_init=sim_config.N_INIT, random_state=sim_config.SEED)
	labels_stream = kmeans.fit_predict(stream)
	labels_cloud = kmeans.predict(cloud)

	pca = PCA(n_components=pca_dims, random_state=sim_config.SEED)
	Z_stream = pca.fit_transform(stream)
	Z_cloud = pca.transform(cloud)

	os.makedirs(out_dir, exist_ok=True)
	plt.style.use(sim_config.VIZ_STYLE)
	colors = get_colors(k)

	stream_cloud_comparison_path = os.path.join(out_dir, f"stream_cloud_comparison_pca{pca_dims}d_k{k}.png")
	cloud_only_path = os.path.join(out_dir, f"cloud_pca{pca_dims}d_k{k}.png")

	plot_cloud_clusters(Z_cloud, labels_cloud, colors, pca_dims, k, cloud_only_path)

	plot_stream_cloud_clusters_comparison(Z_stream, labels_stream, Z_cloud, labels_cloud, colors,
							  pca_dims, k, stream_cloud_comparison_path)

	logger.debug(f"Cloud clusters plot saved in {cloud_only_path}")
	logger.debug(f"Cloud and stream clusters comparison plot saved in {stream_cloud_comparison_path}")

	return {
		"stream_cloud_comparison": stream_cloud_comparison_path,
		"cloud_only": cloud_only_path,
	}
