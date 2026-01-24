import logging
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler


def pick_best_k_by_silhouette(
    X_full_s: np.ndarray,
    k_min: int,
    k_max: int,
    seed: int,
) -> Tuple[int, float]:
    best_k = None
    best_s = -1.0
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = km.fit_predict(X_full_s)
        if len(np.unique(labels)) < 2:
            continue
        s = silhouette_score(X_full_s, labels)
        if s > best_s:
            best_s = float(s)
            best_k = k
    if best_k is None:
        raise ValueError("Could not select K by silhouette (try different k_min/k_max).")
    return best_k, best_s


def run_evaluation_option1_return_metrics(
    original_stream: np.ndarray,
    cloud: np.ndarray,
    k_min: int,
    k_max: int,
    seed: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    if cloud.shape[0] < 2:
        logger.info("Evaluation skipped: cloud has fewer than 2 points.")
        return {
            "eval_skipped": True,
            "reason": "cloud_has_fewer_than_2_points",
        }

    n_full = int(original_stream.shape[0])
    n_cloud = int(cloud.shape[0])
    stored_fraction = float(n_cloud / max(1, n_full))
    compression_factor = float(n_full / max(1, n_cloud))

    logger.info("=== EVALUATION (Option 1) ===")
    logger.info("Full points: %d", n_full)
    logger.info("Cloud points: %d", n_cloud)
    logger.info("Stored fraction (cloud/full): %.6f", stored_fraction)
    logger.info("Compression factor (full/cloud): %.2fx\n", compression_factor)

    scaler = StandardScaler()
    scaler.fit(original_stream)
    X_full_s = scaler.transform(original_stream)
    X_cloud_s = scaler.transform(cloud)

    best_k, best_sil = pick_best_k_by_silhouette(X_full_s, k_min, k_max, seed)
    logger.info("Picked K by silhouette on FULL: K=%d (silhouette=%.6f)\n", best_k, best_sil)

    km_full = KMeans(n_clusters=best_k, n_init=20, random_state=seed)
    labels_full = km_full.fit_predict(X_full_s)

    km_cloud = KMeans(n_clusters=best_k, n_init=20, random_state=seed)
    km_cloud.fit(X_cloud_s)
    labels_full_from_cloud = km_cloud.predict(X_full_s)

    ari = float(adjusted_rand_score(labels_full, labels_full_from_cloud))
    nmi = float(normalized_mutual_info_score(labels_full, labels_full_from_cloud))

    logger.info("Clustering similarity (computed on FULL points):")
    logger.info("ARI(full clustering, cloud-trained clustering on full): %.6f", ari)
    logger.info("NMI(full clustering, cloud-trained clustering on full): %.6f\n", nmi)

    labels_cloud_ref = km_full.predict(X_cloud_s)
    full_props = np.bincount(labels_full, minlength=best_k).astype(float)
    cloud_props = np.bincount(labels_cloud_ref, minlength=best_k).astype(float)
    full_props /= np.sum(full_props)
    cloud_props /= np.sum(cloud_props)

    coverage = float(len(np.unique(labels_cloud_ref)) / best_k)
    max_prop_diff = float(np.max(np.abs(full_props - cloud_props)))

    logger.info("Representation diagnostics (using FULL clustering as reference):")
    logger.info("Cluster coverage in cloud (fraction of clusters present): %.6f", coverage)
    logger.info("Max cluster proportion difference (full vs cloud): %.6f", max_prop_diff)

    return {
        "eval_skipped": False,
        "n_full": n_full,
        "n_cloud": n_cloud,
        "stored_fraction": stored_fraction,
        "compression_factor": compression_factor,
        "best_k": int(best_k),
        "best_silhouette": float(best_sil),
        "ari": ari,
        "nmi": nmi,
        "cluster_coverage": coverage,
        "max_cluster_prop_diff": max_prop_diff,
    }
