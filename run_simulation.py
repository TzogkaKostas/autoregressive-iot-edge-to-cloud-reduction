import argparse
import random
import os
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import SGDRegressor
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.multioutput import MultiOutputRegressor


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--dataset",
		default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
		# default="input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv",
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
		default=0.1,
	)
	return parser.parse_args()


def load_dataset(path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	df = pd.read_csv(path, parse_dates=[" TIMESTAMP"])

	timestamps = df[" TIMESTAMP"].to_numpy()
	df = df.drop(columns=[" TIMESTAMP"])

	# Keep only stationary variables from ADF + KPSS tests
	stationary_vars = [
		" INCLINOMETERYZC",
		" GROUNDSPEED",
		" COMMANDEDRUDDERANGLE",
		" RUDDERANGLE",
		" LATITUDE",
		" VESSELHEAD",
	]
	df = df[stationary_vars]

	columns = list(df.columns)
	return df.to_numpy(), columns, timestamps


def create_model() -> MultiOutputRegressor:
	base_model = SGDRegressor(
		learning_rate="optimal",
		eta0=1e-4,
		tol=None,
		random_state=42,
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
) -> MultiOutputRegressor:
	model = create_model()
	initial_k = min(buffer_size_k, max(1, len(original_stream) - p))
	X_init, Y_init = get_initial_data(original_stream, p, initial_k)
	model.partial_fit(X_init, Y_init)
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
) -> int:
	num_dims = 5
	rmse_per_var = np.sqrt(np.mean((target - prediction) ** 2, axis=0))
	print(f"t={t} -> pred: {prediction[0][:num_dims]}")
	print(f"t={t} -> true: {target[:num_dims]}")
	if diverged:
		print(f"t={t} -> divergence detected")
	print(f"t={t} -> RMSE: {np.round(rmse_per_var[:num_dims], 6)}\n")
	return 1 if diverged else 0


def check_divergence(
	model: MultiOutputRegressor,
	buffer: List[np.ndarray],
	p: int,
	stream_input: np.ndarray,
	threshold: float,
) -> Tuple[bool, float, np.ndarray]:
	buffer_input = np.array(buffer[-p:]).flatten().reshape(1, -1)
	buffer_pred = model.predict(buffer_input)
	stream_pred = model.predict(stream_input)
	rmse = float(np.sqrt(np.mean((stream_pred - buffer_pred) ** 2)))
	print("rmse: ", rmse)
	return rmse > threshold, rmse, buffer_pred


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
) -> Tuple[np.ndarray, List[int]]:
	buffer = list(original_stream[:buffer_size_k])
	cloud = []
	cloud_indices = []

	for t in range(p + buffer_size_k, len(original_stream)):
		# Input(t)  = [x[t-p], x[t-p+1], ... , x[t-1]]
		# Target(t) = x[t]
		input = original_stream[t - p : t].flatten().reshape(1, -1)
		target = original_stream[t]

		if random_draw(t, buffer_size_k):
			update_buffer(buffer, target, buffer_size_k)

		# if len(buffer) < buffer_size_k:
			# print("small buffer", len(buffer))

		if len(buffer) >= buffer_size_k:
			diverged, _, prediction = check_divergence(
				model=model,
				buffer=buffer,
				p=p,
				stream_input=input,
				threshold=divergence_threshold,
			)

			print_debug_info(t, prediction, target, diverged)

			if diverged:
				flush_buffer_to_cloud(buffer, t - len(buffer), cloud, cloud_indices)
			else:
				print("no divergence")

		model.partial_fit(input, target.reshape(1, -1))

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


def run_evalution(
	original_stream: np.ndarray,
	cloud: np.ndarray,
) -> None:
	labels_true = [0] * len(original_stream) + [1] * len(cloud)
	kmeans = KMeans(n_clusters=2, n_init="auto", random_state=42)
	X = np.vstack([original_stream, cloud])
	labels_pred = kmeans.fit_predict(X)
	ari = adjusted_rand_score(labels_true, labels_pred)
	print("ARI:", ari)


def main() -> None:
	args = parse_args()
	original_stream, columns, timestamps = load_dataset(args.dataset)

	print(f"Dataset: {args.dataset} | p: {args.p} | d: {args.d} | k: {args.k}")

	model = initialization(original_stream, args.p, args.k)

	cloud, cloud_indices = run_simulation(
		original_stream=original_stream,
		p=args.p,
		buffer_size_k=args.k,
		divergence_threshold=args.d,
		model=model,
	)

	run_evalution(original_stream, cloud)

	save_cloud(cloud, columns, timestamps, cloud_indices)

if __name__ == "__main__":
	main()
