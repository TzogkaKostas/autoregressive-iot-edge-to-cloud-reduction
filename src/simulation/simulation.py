import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from .config import DEBUG_DIMS_DEFAULT
from .io import logger


@dataclass
class CloudData:
	cloud: List[np.ndarray] | np.ndarray
	cloud_indices: List[int]
	columns: Optional[List[str]] = None
	timestamps: Optional[np.ndarray] = None

	def finalize(self) -> None:
		if isinstance(self.cloud, list):
			self.cloud = np.array(self.cloud)


def random_draw(i: int, k: int) -> bool:
	j = random.randint(0, i)
	return j <= k


def update_buffer(
	buffer: List[np.ndarray],
	target: np.ndarray,
	buffer_size_k: int,
) -> None:
	if len(buffer) == buffer_size_k:
		logger.debug(f"pop buffer")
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
	logger.debug(f"t={t} -> pred(raw units): {np.round(prediction[0][:num_dims], 6)}")
	logger.debug(f"t={t} -> true(raw units): {np.round(target[:num_dims], 6)}")
	if diverged:
		logger.info(f"t={t} -> divergence detected")
	logger.debug(f"t={t} -> RMSE(raw units): {np.round(rmse_per_var[:num_dims], 6)}\n")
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
	if len(buffer) < p:
		raise ValueError(f"Buffer has {len(buffer)} points, but p={p}. Need at least p points.")

	buffer_input_raw = np.array(buffer[-p:]).flatten().reshape(1, -1)
	buffer_input_scaled = x_scaler.transform(buffer_input_raw)

	buffer_pred_scaled = model.predict(buffer_input_scaled)
	stream_pred_scaled = model.predict(stream_input_scaled)

	rmse = float(np.sqrt(np.mean((stream_pred_scaled - buffer_pred_scaled) ** 2)))
	logger.debug(f"rmse(scaled-space between preds): {rmse}")

	buffer_pred_raw = y_scaler.inverse_transform(buffer_pred_scaled)
	return rmse > threshold, rmse, buffer_pred_raw


def flush_buffer_to_cloud(
	buffer: List[np.ndarray],
	start_index: int,
	cloud_data: CloudData,
) -> None:
	for i, x in enumerate(buffer):
		cloud_data.cloud.append(x)
		cloud_data.cloud_indices.append(start_index + i)
	buffer.clear()


def simulation(
	stream: np.ndarray,
	p: int,
	buffer_size_k: int,
	divergence_threshold: float,
	model: MultiOutputRegressor,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
	debug_dims: int = DEBUG_DIMS_DEFAULT,
) -> Tuple[CloudData, Dict[str, Any]]:
	"""
	Returns:
	- cloud_data
	- sim_stats: num_divergences, avg_rmse_pred_diff_scaled, max_rmse_pred_diff_scaled, sim_duration_sec
	"""
	sim_start = time.time()

	buffer = list(stream[:buffer_size_k])
	cloud_data = CloudData(cloud=[], cloud_indices=[])

	num_divergences = 0
	rmse_sum = 0.0
	rmse_count = 0
	rmse_max = 0.0

	for t in range(p + buffer_size_k, len(stream)):
		input_raw = stream[t - p : t].flatten().reshape(1, -1)
		target_raw = stream[t].reshape(1, -1)
		target_flat = stream[t]

		if random_draw(t, buffer_size_k):
			update_buffer(buffer, target_flat, buffer_size_k)

		x_scaler.partial_fit(input_raw)
		y_scaler.partial_fit(target_raw)

		input_scaled = x_scaler.transform(input_raw)
		target_scaled = y_scaler.transform(target_raw)

		if len(buffer) >= buffer_size_k:
			diverged, rmse, prediction = check_divergence(
				model=model,
				buffer=buffer,
				p=p,
				stream_input_scaled=input_scaled,
				threshold=divergence_threshold,
				x_scaler=x_scaler,
				y_scaler=y_scaler,
			)

			rmse_sum += rmse
			rmse_count += 1
			if rmse > rmse_max:
				rmse_max = rmse

			print_debug_info(
				t=t,
				prediction=prediction,
				target=target_flat,
				diverged=diverged,
				num_dims=min(debug_dims, target_flat.shape[0]),
			)

			if diverged:
				num_divergences += 1
				flush_buffer_to_cloud(buffer, t - len(buffer), cloud_data)
			else:
				logger.debug(f"t={t} -> no divergence\n")

		model.partial_fit(input_scaled, target_scaled)

	flush_buffer_to_cloud(buffer, len(stream) - len(buffer), cloud_data)

	sim_dur = float(round(time.time() - sim_start, 3))
	avg_rmse = float(rmse_sum / rmse_count) if rmse_count > 0 else float("nan")

	sim_stats = {
		"num_divergences": int(num_divergences),
		"avg_rmse_pred_diff_scaled": float(avg_rmse),
		"max_rmse_pred_diff_scaled": float(rmse_max),
		"rmse_count": int(rmse_count),
		"sim_duration_sec": float(sim_dur),
	}

	cloud_data.finalize()
	return cloud_data, sim_stats
