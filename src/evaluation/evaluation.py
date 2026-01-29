from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from simulation import config as sim_config
from simulation.logging import logger


def pick_best_k_by_silhouette(stream: np.ndarray) -> Tuple[int, float]:
	selected_k = None
	score = -1.0
	for k in range(sim_config.EVAL_K_MIN, sim_config.EVAL_K_MAX + 1):
		km = KMeans(n_clusters=k, n_init=sim_config.N_INIT, random_state=sim_config.SEED)
		labels = km.fit_predict(stream)
		if len(np.unique(labels)) < 2:
			continue
		s = silhouette_score(stream, labels)
		if s > score:
			score = s
			selected_k = k
	if selected_k is None:
		raise ValueError("Could not select K by silhouette (check evaluation K range).")
	return selected_k, score


def evaluate_simulation(stream: np.ndarray, cloud: np.ndarray) -> Dict[str, Any]:
	logger.info("==================== SIMULATION EVALUATION ====================")

	if sim_config.CLUSTERING_SCALING_EVAL:
		logger.info("Data scaling: on")
		scaler = StandardScaler()
		scaler.fit(stream)
		stream = scaler.transform(stream)
		cloud = scaler.transform(cloud)

	selected_k, score = sim_config.CLUSTER_K, -1

	if selected_k == -1:
		selected_k, score = pick_best_k_by_silhouette(stream)
		logger.info(f"Selected K by silhouette on stream: K={selected_k}, silhouette={score:.6f}")

	logger.info(f"Using K={selected_k} for clustering")

	km_stream = KMeans(n_clusters=selected_k, n_init=sim_config.N_INIT, random_state=sim_config.SEED)
	labels_stream = km_stream.fit_predict(stream)

	km_cloud = KMeans(n_clusters=selected_k, n_init=sim_config.N_INIT, random_state=sim_config.SEED)
	km_cloud.fit(cloud)
	labels_stream_from_cloud = km_cloud.predict(stream)

	ari = adjusted_rand_score(labels_stream, labels_stream_from_cloud)
	nmi = normalized_mutual_info_score(labels_stream, labels_stream_from_cloud)
	logger.info(f"ARI: {ari:.6f}")
	logger.info(f"NMI: {nmi:.6f}")

	n_stream = stream.shape[0]
	n_cloud = cloud.shape[0]
	stored_fraction = n_cloud / n_stream
	logger.info(f"Number of data points: stream={n_stream}, cloud={n_cloud}")
	logger.info(f"Storage ratio (cloud/stream): {stored_fraction:.6f}")

	labels_cloud_ref = km_stream.predict(cloud)
	stream_props = np.bincount(labels_stream, minlength=selected_k).astype(float)
	cloud_props = np.bincount(labels_cloud_ref, minlength=selected_k).astype(float)
	stream_props /= np.sum(stream_props)
	cloud_props /= np.sum(cloud_props)

	coverage = len(np.unique(labels_cloud_ref)) / selected_k
	logger.info(f"Stream cluster proportions: {stream_props}")
	logger.info(f"Cloud cluster proportions: {cloud_props}")
	logger.info(f"Cloud cluster coverage: {coverage:.6f}")
	logger.info("")

	return {
		"selected_k": selected_k,
		"silhouette_score": score,
		"ari": ari,
		"nmi": nmi,
		"n_stream": n_stream,
		"n_cloud": n_cloud,
		"stored_fraction": stored_fraction,
		"stream_props": stream_props,
		"cloud_props": cloud_props,
		"cloud_cluster_coverage": coverage,
	}
