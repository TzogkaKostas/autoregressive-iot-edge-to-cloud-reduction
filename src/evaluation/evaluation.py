from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from simulation.config import (
	CLUSTER_SCALE_EVAL,
	EVAL_K_DEFAULT,
	EVAL_K_MAX_DEFAULT,
	EVAL_K_MIN_DEFAULT,
	SEED,
)
from simulation.experiment_utils import logger


def pick_best_k_by_silhouette(stream: np.ndarray) -> Tuple[int, float]:
	selected_k = None
	score = -1.0
	for k in range(EVAL_K_MIN_DEFAULT, EVAL_K_MAX_DEFAULT + 1):
		km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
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


def run_evaluation(stream: np.ndarray, cloud: np.ndarray) -> Dict[str, Any]:
	if cloud.shape[0] < 2:
		logger.info(f"Evaluation skipped: cloud has fewer than 2 points.")
		return {
			"eval_skipped": True,
			"reason": "cloud_has_fewer_than_2_points",
		}

	n_stream = stream.shape[0]
	n_cloud = cloud.shape[0]
	stored_fraction = n_cloud / max(1, n_stream)
	compression_factor = n_stream / max(1, n_cloud)

	logger.info("=== EVALUATION ===")
	logger.info(f"Points: stream={n_stream}, cloud={n_cloud}")
	logger.info(f"Storage ratio (cloud/stream): {stored_fraction:.6f}")
	logger.info(f"Compression factor (stream/cloud): {compression_factor:.2f}x\n")

	if CLUSTER_SCALE_EVAL:
		scaler = StandardScaler()
		scaler.fit(stream)
		stream = scaler.transform(stream)
		cloud = scaler.transform(cloud)
	else:
		stream = stream
		cloud = cloud

	selected_k, score = EVAL_K_DEFAULT, -1

	if selected_k == -1:
		selected_k, score = pick_best_k_by_silhouette(stream)
		logger.info(f"Selected K by silhouette on stream: K={selected_k}, silhouette={score:.6f}\n")

	logger.info(f"Using K={selected_k} for evaluation\n")

	km_stream = KMeans(n_clusters=selected_k, n_init=20, random_state=SEED)
	labels_stream = km_stream.fit_predict(stream)

	km_cloud = KMeans(n_clusters=selected_k, n_init=20, random_state=SEED)
	km_cloud.fit(cloud)
	labels_stream_from_cloud = km_cloud.predict(stream)

	ari = adjusted_rand_score(labels_stream, labels_stream_from_cloud)
	nmi = normalized_mutual_info_score(labels_stream, labels_stream_from_cloud)

	logger.info("Clustering similarity (stream reference):")
	logger.info(f"ARI: {ari:.6f}")
	logger.info(f"NMI: {nmi:.6f}\n")

	labels_cloud_ref = km_stream.predict(cloud)
	stream_props = np.bincount(labels_stream, minlength=selected_k).astype(float)
	cloud_props = np.bincount(labels_cloud_ref, minlength=selected_k).astype(float)
	stream_props /= np.sum(stream_props)
	cloud_props /= np.sum(cloud_props)

	coverage = len(np.unique(labels_cloud_ref)) / selected_k
	max_prop_diff = np.max(np.abs(stream_props - cloud_props))

	logger.info("Representation diagnostics (stream reference):")
	logger.info(f"Cluster coverage in cloud (fraction present): {coverage:.6f}")
	logger.info(f"Max cluster proportion gap (stream vs cloud): {max_prop_diff:.6f}")

	return {
		"eval_skipped": False,
		"n_stream": n_stream,
		"n_cloud": n_cloud,
		"stored_fraction": stored_fraction,
		"compression_factor": compression_factor,
		"selected_k": selected_k,
		"silhouette_score": score,
		"ari": ari,
		"nmi": nmi,
		"cluster_coverage": coverage,
		"max_cluster_prop_diff": max_prop_diff,
	}
