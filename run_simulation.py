import argparse
import random
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import SGDRegressor
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.multioutput import MultiOutputRegressor



def parse_args():
	parser = argparse.ArgumentParser(description="Run online multi-output SGD regression simulation.")
	parser.add_argument(
		"--dataset",
		default="input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv",
		# default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
		help="Path to the CSV dataset (default: DATASET_CMA_CGM_NERVAL_5min_cropped.csv)",
	)
	parser.add_argument(
		"--p",
		type=int,
		default=3,
		help="Window length p for the SGD regressor (default: 3)",
	)
	parser.add_argument(
		"--sgd-buffer",
		type=int,
		default=5,
		help="Initial buffer size k for the SGD regressor (default: 5)",
	)
	parser.add_argument(
		"--div-threshold",
		type=float,
		default=0.1,
		help="RMSE threshold for marking a point as divergent (default: 0.1)",
	)
	return parser.parse_args()


def load_dataset(path: str) -> np.ndarray:
	"""Load dataset and return numpy array."""

	df = pd.read_csv(
		path,
		index_col=-1,
		parse_dates=[-1]
	)

	df.columns = df.columns.str.strip()
	return df.to_numpy(), df.shape


def create_model() -> MultiOutputRegressor:
	"""Create the multi-output SGD model."""
	base_model = SGDRegressor(
		learning_rate="constant",
		eta0=0.001,
		tol=None,
		random_state=42,
	)
	return MultiOutputRegressor(base_model)


def get_initial_data(original_stream: np.ndarray, p: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
	"""Prepare the initial rolling window data for the SGD regressor."""
	X_init = []
	Y_init = []

	for i in range(0, k):
		X_init.append(original_stream[i : i + p].flatten())
		Y_init.append(original_stream[i + p])

	return np.array(X_init), np.array(Y_init)


def initilization(original_stream: np.ndarray, p: int, buffer_size_k: int) -> MultiOutputRegressor:
	"""Create and prime the model with the initial windowed data."""
	model = create_model()

	initial_k = min(buffer_size_k, max(1, len(original_stream) - p))
	X_init, Y_init = get_initial_data(original_stream, p, initial_k)
	
	model.partial_fit(X_init, Y_init)

	return model


def random_draw(i: int, k: int) -> bool:
	"""Algorithm R draw to decide whether to update the buffer."""
	j = random.randint(0, i)
	return j <= k


def update_buffer(buffer: list, item: np.ndarray, buffer_size_k: int) -> None:
	"""Maintain fixed-size buffer for Algorithm R."""
	if len(buffer) == buffer_size_k:
		buffer.pop(0)
	buffer.append(item)


def print_debug_info(t: int, prediction: np.ndarray, item: np.ndarray, diverged: bool) -> int:
	"""Debug printing for each step; returns updated divergence count increment."""
	num_dims = 4
	rmse_per_var = np.sqrt(np.mean((item - prediction) ** 2, axis=0))
	print(f"t={t} -> pred: {prediction[0][:num_dims]}")
	print(f"t={t} -> true: {item[0][:num_dims]}")
	if diverged:
		print(f"t={t} -> divergence detected")
	print(f"t={t} -> RMSE: {np.round(rmse_per_var[:num_dims], 6)}\n")
	return 1 if diverged else 0


def check_divergence_TEST_HOOK(current_item: np.ndarray) -> Tuple[bool, float, np.ndarray]:
	"""Testing-only divergence helper; returns flag, rmse placeholder, and predicted placeholder."""
	rand_in = random.random()
	flag = True if rand_in > 0.95 else False
	placeholder_pred = np.full_like(current_item, -1)
	return flag, -1.0, placeholder_pred


def check_divergence(
	model: MultiOutputRegressor,
	buffer: list,
	p: int,
	stream_lags: np.ndarray,
	threshold: float,
) -> Tuple[bool, float, np.ndarray]:
	"""Check divergence using distance between stream-based and buffer-based estimates."""
	buffer_lags = np.array(buffer[-p:]).flatten().reshape(1, -1)
	buffer_pred = model.predict(buffer_lags)
	stream_pred = model.predict(stream_lags)

	# Distance between MAR-like estimates.
	rmse = float(np.sqrt(np.mean((stream_pred - buffer_pred) ** 2)))
	return rmse > threshold, rmse, buffer_pred


def run_simulation(
	original_stream: np.ndarray,
	p: int,
	buffer_size_k: int,
	divergence_threshold: float,
	model: MultiOutputRegressor,
):
	NUM_DIMS = 4
	buffer = list(original_stream[:buffer_size_k])
	cloud = []
	divergence_count = 0

	for t in range(p + buffer_size_k, len(original_stream)):
		lags = original_stream[t - p : t].flatten().reshape(1, -1)
		item = original_stream[t].reshape(1, -1)

		if random_draw(t, buffer_size_k):
			update_buffer(buffer, item, buffer_size_k)

		if len(buffer) >= p:
			diverged, rmse_scalar, prediction = check_divergence(
				model=model,
				buffer=buffer,
				p=p,
				stream_lags=lags,
				threshold=divergence_threshold,
			)

			divergence_count += print_debug_info(t, prediction, item, diverged)

			if diverged:
				cloud.extend(buffer)
				buffer = []

		model.partial_fit(lags, item)

	x_n = original_stream[-p:].flatten().reshape(1, -1)
	y_n = model.predict(x_n)

	print(f"xn-p, ..., xn: {x_n}")
	print(f"predicted xn+1: {y_n[0][:NUM_DIMS]}")
	print(f"Divergences detected: {divergence_count}")

	return cloud


def run_evalution(original_stream: np.ndarray, cloud) -> None:
	"""Evaluation mirroring simulation.py."""
	cloud_array = np.array(cloud) if cloud else np.empty((0, original_stream.shape[1]))
	combined_vectors = np.vstack([original_stream, cloud_array]) if len(cloud_array) else original_stream
	labels_true = [0] * len(original_stream) + [1] * len(cloud)

	if len(combined_vectors) and len(labels_true) == len(combined_vectors):
		features = combined_vectors[:, :-1]
		kmeans = KMeans(n_clusters=2, n_init="auto", random_state=42)
		labels_pred = kmeans.fit_predict(features)
		ari = adjusted_rand_score(labels_true, labels_pred)
		print(f"Cloud size: {len(cloud)}")
		print(f"ARI: {ari}")
	else:
		print("Skipping evaluation: no cloud points collected.")


def main():
	args = parse_args()
	original_stream, shape = load_dataset(args.dataset)
	print(f"Loaded dataset {args.dataset} with shape {shape}")

	model = initilization(original_stream, args.p, args.sgd_buffer)

	cloud = run_simulation(
		original_stream=original_stream,
		p=args.p,
		buffer_size_k=args.sgd_buffer,
		divergence_threshold=args.div_threshold,
		model=model,
	)

	run_evalution(original_stream, cloud)


if __name__ == "__main__":
	main()
