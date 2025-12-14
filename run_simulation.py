import argparse
import random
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
		# default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
		default="input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv",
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
		default=10,
	)
	parser.add_argument(
		"-d",
		"--threshold_d",
		dest="d",
		type=float,
		default=0.1,
	)
	return parser.parse_args()


def load_dataset(path: str) -> Tuple[np.ndarray, Tuple[int, int]]:
	df = pd.read_csv(
		path,
		index_col=-1,
		parse_dates=[-1]
	)
	df.columns = df.columns.str.strip()
	return df.to_numpy(), df.shape


def create_model() -> MultiOutputRegressor:
	base_model = SGDRegressor(
		learning_rate="constant",
		eta0=0.001,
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


def initilization(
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
	item: np.ndarray,
	buffer_size_k: int,
) -> None:
	if len(buffer) == buffer_size_k:
		buffer.pop(0)
	buffer.append(item)


def print_debug_info(
	t: int,
	prediction: np.ndarray,
	item: np.ndarray,
	diverged: bool,
) -> int:
	num_dims = 4
	rmse_per_var = np.sqrt(np.mean((item - prediction) ** 2, axis=0))
	print(f"t={t} -> pred: {prediction[0][:num_dims]}")
	print(f"t={t} -> true: {item[:num_dims]}")
	if diverged:
		print(f"t={t} -> divergence detected")
	print(f"t={t} -> RMSE: {np.round(rmse_per_var[:num_dims], 6)}\n")
	return 1 if diverged else 0


def check_divergence(
	model: MultiOutputRegressor,
	buffer: List[np.ndarray],
	p: int,
	stream_lags: np.ndarray,
	threshold: float,
) -> Tuple[bool, float, np.ndarray]:
	buffer_lags = np.array(buffer[-p:]).flatten().reshape(1, -1)
	buffer_pred = model.predict(buffer_lags)
	stream_pred = model.predict(stream_lags)
	rmse = float(np.sqrt(np.mean((stream_pred - buffer_pred) ** 2)))
	return rmse > threshold, rmse, buffer_pred


def run_simulation(
	original_stream: np.ndarray,
	p: int,
	k: int,
	threshold: float,
	model: MultiOutputRegressor,
) -> np.ndarray:
	buffer = list(original_stream[:k])
	cloud = []
	divergence_count = 0

	for t in range(p + k, len(original_stream)):
		lags = original_stream[t - p : t].flatten().reshape(1, -1)
		item = original_stream[t]

		if random_draw(t, k):
			update_buffer(buffer, item, k)

		if len(buffer) >= p:
			diverged, _, prediction = check_divergence(
				model=model,
				buffer=buffer,
				p=p,
				stream_lags=lags,
				threshold=threshold,
			)
			divergence_count += print_debug_info(t, prediction, item, diverged)
			if diverged:
				for x in buffer:
					cloud.append(x)
				buffer.clear()

		model.partial_fit(lags, item.reshape(1, -1))

	x_n = original_stream[-p:].flatten().reshape(1, -1)
	y_n = model.predict(x_n)

	print(f"xn-p, ..., xn: {x_n}")
	print(f"predicted xn+1: {y_n[0][:4]}")
	print(f"Divergences detected: {divergence_count}")

	return np.array(cloud)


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
	original_stream, shape = load_dataset(args.dataset)

	print(f"Dataset: {args.dataset, shape} | p: {args.p} | d: {args.d} | k: {args.k}")

	model = initilization(original_stream, args.p, args.k)

	cloud = run_simulation(
		original_stream=original_stream,
		p=args.p,
		k=args.k,
		threshold=args.d,
		model=model,
	)

	run_evalution(original_stream, cloud)


if __name__ == "__main__":
	main()
