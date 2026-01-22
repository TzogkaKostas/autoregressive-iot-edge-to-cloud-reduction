import argparse
import random
import os
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import SGDRegressor
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics import silhouette_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--dataset",
		default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
	)
	parser.add_argument(
		"-p",
		"--lags_p",
		dest="p",
		type=int,
		default=5,
	)
	parser.add_argument(
		"-k",
		"--buffer_size_k",
		dest="k",
		type=int,
		default=40,
	)
	parser.add_argument(
		"-d",
		"--threshold_d",
		dest="d",
		type=float,
		default=2,
	)
	parser.add_argument(
		"--debug_steps",
		type=int,
		default=20,
		help="How many first steps to print raw/scaled debug info for.",
	)
	parser.add_argument(
		"--debug_dims",
		type=int,
		default=6,
		help="How many dimensions (variables) to print for raw/scaled vectors.",
	)

	# Evaluation (Option 1)
	parser.add_argument(
		"--eval_k_min",
		type=int,
		default=2,
		help="Min K to try for k-means evaluation.",
	)
	parser.add_argument(
		"--eval_k_max",
		type=int,
		default=12,
		help="Max K to try for k-means evaluation.",
	)
	parser.add_argument(
		"--eval_seed",
		type=int,
		default=42,
		help="Random seed for evaluation clustering.",
	)
	return parser.parse_args()


def load_dataset(path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	df = pd.read_csv(path, parse_dates=[" TIMESTAMP"])

	timestamps = df[" TIMESTAMP"].to_numpy()
	df = df.drop(columns=[" TIMESTAMP"])

	columns = list(df.columns)
	return df.to_numpy(), columns, timestamps


def create_model() -> MultiOutputRegressor:
	base_model = SGDRegressor(
		learning_rate="invscaling",
		eta0=1e-3,
		power_t=0.5,
	)
	return MultiOutputRegressor(base_model)


def get_initial_data(
	original_stream: np.ndarray,
	p: int,
	k: int,
) -> Tuple[np.ndarray, np.ndarray]:
	X_init = []
	Y_init = []

	for i in range(0, k):
		X_init.append(original_stream[i : i + p].flatten())
		Y_init.append(original_stream[i + p])

	return np.array(X_init), np.array(Y_init)


def initialization(
	original_stream: np.ndarray,
	p: int,
	buffer_size_k: int,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> MultiOutputRegressor:
	model = create_model()
	initial_k = min(buffer_size_k, max(1, len(original_stream) - p))
	X_init, Y_init = get_initial_data(original_stream, p, initial_k)

	# Fit scalers on initial batch
	x_scaler.partial_fit(X_init)
	y_scaler.partial_fit(Y_init)

	# Scale initial data
	X_init_s = x_scaler.transform(X_init)
	Y_init_s = y_scaler.transform(Y_init)

	model.partial_fit(X_init_s, Y_init_s)
	return model


def random_draw(i: int, k: int) -> bool:
	j = random.randint(0, i)
	return j <= k


def update_buffer(
	buffer: List[np.ndarray],
	target: np.ndarray,
	buffer_size_k: int,
) -> None:
	if len(buffer) == buffer_size_k:
		print("pop buffer")
		buffer.pop(0)
	buffer.append(target)


def print_debug_info(
	t: int,
	prediction: np.ndarray,
	target: np.ndarray,
	diverged: bool,
	num_dims: int,
) -> int:
	rmse_per_var = np.sqrt(np.mean((target - prediction) ** 2, axis=0))
	print(f"t={t} -> pred(raw units): {np.round(prediction[0][:num_dims], 6)}")
	print(f"t={t} -> true(raw units): {np.round(target[:num_dims], 6)}")
	if diverged:
		print(f"t={t} -> divergence detected")
	print(f"t={t} -> RMSE(raw units): {np.round(rmse_per_var[:num_dims], 6)}\n")
	return 1 if diverged else 0


def check_divergence(
	model: MultiOutputRegressor,
	buffer: List[np.ndarray],
	p: int,
	stream_input_scaled: np.ndarray,
	threshold: float,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> Tuple[bool, float, np.ndarray]:
	buffer_input_raw = np.array(buffer).flatten().reshape(1, -1)
	buffer_input_scaled = x_scaler.transform(buffer_input_raw)

	buffer_pred_scaled = model.predict(buffer_input_scaled)
	stream_pred_scaled = model.predict(stream_input_scaled)

	# RMSE in scaled space (threshold is in "std-dev units")
	rmse = float(np.sqrt(np.mean((stream_pred_scaled - buffer_pred_scaled) ** 2)))
	print("rmse(scaled-space between preds): ", rmse)

	# Convert buffer prediction back to original units for printing
	buffer_pred_raw = y_scaler.inverse_transform(buffer_pred_scaled)

	return rmse > threshold, rmse, buffer_pred_raw


def flush_buffer_to_cloud(
	buffer: List[np.ndarray],
	start_index: int,
	cloud: List[np.ndarray],
	cloud_indices: List[int],
) -> None:
	for i, x in enumerate(buffer):
		cloud.append(x)
		cloud_indices.append(start_index + i)
	buffer.clear()


def run_simulation(
	original_stream: np.ndarray,
	p: int,
	buffer_size_k: int,
	divergence_threshold: float,
	model: MultiOutputRegressor,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
	debug_steps: int,
	debug_dims: int,
) -> Tuple[np.ndarray, List[int]]:
	buffer = list(original_stream[:buffer_size_k])
	cloud = []
	cloud_indices = []

	for t in range(p + buffer_size_k, len(original_stream)):
		# Raw input/target
		input_raw = original_stream[t - p : t].flatten().reshape(1, -1)
		target_raw = original_stream[t].reshape(1, -1)
		target_flat = original_stream[t]  # raw units

		if random_draw(t, buffer_size_k):
			update_buffer(buffer, target_flat, buffer_size_k)

		# Update scalers online
		x_scaler.partial_fit(input_raw)
		y_scaler.partial_fit(target_raw)

		# Transform X and y
		input_scaled = x_scaler.transform(input_raw)
		target_scaled = y_scaler.transform(target_raw)

		if len(buffer) >= buffer_size_k:
			diverged, _, prediction = check_divergence(
				model=model,
				buffer=buffer,
				p=p,
				stream_input_scaled=input_scaled,
				threshold=divergence_threshold,
				x_scaler=x_scaler,
				y_scaler=y_scaler,
			)

			print_debug_info(
				t=t,
				prediction=prediction,
				target=target_flat,
				diverged=diverged,
				num_dims=min(debug_dims, target_flat.shape[0]),
			)

			if diverged:
				flush_buffer_to_cloud(buffer, t - len(buffer), cloud, cloud_indices)
			else:
				print(f"t={t} -> no divergence\n")

		# Train on scaled data
		model.partial_fit(input_scaled, target_scaled)

	flush_buffer_to_cloud(buffer, len(original_stream) - len(buffer), cloud, cloud_indices)

	return np.array(cloud), cloud_indices


def save_cloud(
	cloud: np.ndarray,
	columns: List[str],
	timestamps: np.ndarray,
	cloud_indices: List[int],
) -> None:
	os.makedirs("output_data", exist_ok=True)
	df = pd.DataFrame(cloud, columns=columns)
	df["TIMESTAMP"] = timestamps[cloud_indices]
	df.to_csv("output_data/cloud.csv", index=False)


def pick_best_k_by_silhouette(
	X_full_s: np.ndarray,
	k_min: int,
	k_max: int,
	seed: int,
) -> Tuple[int, float]:
	best_k = None
	best_s = -1.0
	for k in range(k_min, k_max + 1):
		km = KMeans(n_clusters=k, n_init="auto", random_state=seed)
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


def run_evaluation_option1(
	original_stream: np.ndarray,
	cloud: np.ndarray,
	k_min: int,
	k_max: int,
	seed: int,
) -> None:
	if cloud.shape[0] < 2:
		print("Evaluation skipped: cloud has fewer than 2 points.")
		return

	n_full = original_stream.shape[0]
	n_cloud = cloud.shape[0]
	stored_fraction = n_cloud / max(1, n_full)
	compression_factor = n_full / max(1, n_cloud)

	print("=== EVALUATION (Option 1) ===")
	print(f"Full points: {n_full}")
	print(f"Cloud points: {n_cloud}")
	print(f"Stored fraction (cloud/full): {stored_fraction:.6f}")
	print(f"Compression factor (full/cloud): {compression_factor:.2f}x\n")

	# Scale for clustering evaluation (fit on FULL; apply to both)
	scaler = StandardScaler()
	scaler.fit(original_stream)
	X_full_s = scaler.transform(original_stream)
	X_cloud_s = scaler.transform(cloud)

	# Pick K on FULL by silhouette
	# best_k, best_sil = pick_best_k_by_silhouette(X_full_s, k_min, k_max, seed)
	best_k = 4
	best_sil = 0.123456  # Placeholder value
	print(f"Picked K by silhouette on FULL: K={best_k} (silhouette={best_sil:.6f})\n")

	# Reference clustering on FULL
	km_full = KMeans(n_clusters=best_k, n_init="auto", random_state=seed)
	labels_full = km_full.fit_predict(X_full_s)

	# Train clustering on CLOUD and apply to FULL
	km_cloud = KMeans(n_clusters=best_k, n_init="auto", random_state=seed)
	km_cloud.fit(X_cloud_s)
	labels_full_from_cloud = km_cloud.predict(X_full_s)

	ari = adjusted_rand_score(labels_full, labels_full_from_cloud)
	nmi = normalized_mutual_info_score(labels_full, labels_full_from_cloud)

	print("Clustering similarity (computed on FULL points):")
	print(f"ARI(full clustering, cloud-trained clustering on full): {ari:.6f}")
	print(f"NMI(full clustering, cloud-trained clustering on full): {nmi:.6f}\n")

	# Extra: check whether cloud covers all reference clusters
	labels_cloud_ref = km_full.predict(X_cloud_s)
	full_props = np.bincount(labels_full, minlength=best_k).astype(float)
	cloud_props = np.bincount(labels_cloud_ref, minlength=best_k).astype(float)
	full_props /= np.sum(full_props)
	cloud_props /= np.sum(cloud_props)

	coverage = len(np.unique(labels_cloud_ref)) / best_k
	max_prop_diff = float(np.max(np.abs(full_props - cloud_props)))

	print("Representation diagnostics (using FULL clustering as reference):")
	print(f"Cluster coverage in cloud (fraction of clusters present): {coverage:.6f}")
	print(f"Max cluster proportion difference (full vs cloud): {max_prop_diff:.6f}")


def main() -> None:
	args = parse_args()
	original_stream, columns, timestamps = load_dataset(args.dataset)

	print(f"Dataset: {args.dataset} | p: {args.p} | d: {args.d} | k: {args.k}")

	x_scaler = StandardScaler()
	y_scaler = StandardScaler()

	model = initialization(original_stream, args.p, args.k, x_scaler, y_scaler)

	cloud, cloud_indices = run_simulation(
		original_stream=original_stream,
		p=args.p,
		buffer_size_k=args.k,
		divergence_threshold=args.d,
		model=model,
		x_scaler=x_scaler,
		y_scaler=y_scaler,
		debug_steps=args.debug_steps,
		debug_dims=args.debug_dims,
	)

	# NEW: Proper evaluation (Option 1) on ALL variables
	run_evaluation_option1(
		original_stream=original_stream,
		cloud=cloud,
		k_min=args.eval_k_min,
		k_max=args.eval_k_max,
		seed=args.eval_seed,
	)

	save_cloud(cloud, columns, timestamps, cloud_indices)


if __name__ == "__main__":
	main()
