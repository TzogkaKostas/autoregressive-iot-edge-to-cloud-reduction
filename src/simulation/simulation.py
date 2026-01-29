import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from . import config as sim_config
from .logging import logger
from .types import CloudData


def random_draw(i: int, k: int) -> bool:
	j = random.randint(0, i)
	return j <= k


def update_buffer(
	buffer: List[np.ndarray],
	target: np.ndarray,
	buffer_size_k: int,
) -> None:
	if len(buffer) == buffer_size_k:
		logger.debug(f"Pop buffer(0)")
		buffer.pop(0)
	buffer.append(target)


def print_debug_info(
	t: int,
	prediction: np.ndarray,
	target: np.ndarray,
	diverged: bool,
	rmse_scaled: float,
) -> None:
	num_dims = min(sim_config.DEBUG_DIMS_DEFAULT, target.shape[0])
	rmse_per_var = np.sqrt(np.mean((target - prediction) ** 2, axis=0))
	logger.debug(f"t={t} | RSME of buffer and stream Projections (scaled): {rmse_scaled:.6f}")
	logger.debug(
		f"t={t} | Projection vs True vector (only first {num_dims} dimensions):\n"
		f"  Projection[:{num_dims}]: {np.round(prediction[0][:num_dims], 6)}\n"
		f"  True[:{num_dims}]: {np.round(target[:num_dims], 6)}\n"
		f"  RMSE per variable[:{num_dims}]: {np.round(rmse_per_var[:num_dims], 6)}"
	)
	if diverged:
		logger.info(f"t={t} | Projection divergence detected{3*'\n'}")
	else:
		logger.debug(f"t={t} | No divergence detected{3*'\n'}")


def check_projection_divergence(
	model: MultiOutputRegressor,
	buffer: List[np.ndarray],
	lags_p: int,
	stream_input_scaled: np.ndarray,
	threshold: float,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> Tuple[bool, float, np.ndarray]:
	buffer_input = np.array(buffer[-lags_p:]).flatten().reshape(1, -1)
	buffer_input_scaled = x_scaler.transform(buffer_input)

	buffer_projection_scaled = model.predict(buffer_input_scaled)
	stream_projection_scaled = model.predict(stream_input_scaled)

	rmse = np.sqrt(np.mean((stream_projection_scaled - buffer_projection_scaled) ** 2))

	buffer_projection = y_scaler.inverse_transform(buffer_projection_scaled)
	return rmse > threshold, rmse, buffer_projection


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
	model: MultiOutputRegressor,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> Tuple[CloudData, Dict[str, Any]]:
	simulation_start = time.time()

	lags_p = sim_config.LAGS_P
	buffer_size_k = sim_config.BUFFER_SIZE_K
	divergence_threshold = sim_config.THRESHOLD_D

	buffer = list(stream[:buffer_size_k])
	cloud_data = CloudData(cloud=[], cloud_indices=[])

	num_divergence_checks = 0
	num_divergences = 0
	rmse_sum = 0.0
	max_rmse_scaled = 0.0

	for t in range(lags_p + buffer_size_k, len(stream)):
		input = stream[t - lags_p : t].flatten().reshape(1, -1)
		target = stream[t].reshape(1, -1)

		if random_draw(t, buffer_size_k):
			update_buffer(buffer, target.ravel(), buffer_size_k)

		x_scaler.partial_fit(input)
		y_scaler.partial_fit(target)

		input_scaled = x_scaler.transform(input)
		target_scaled = y_scaler.transform(target)

		if len(buffer) >= buffer_size_k:
			diverged, rmse, projection = check_projection_divergence(
				model,
				buffer,
				lags_p,
				input_scaled,
				divergence_threshold,
				x_scaler,
				y_scaler,
			)

			num_divergence_checks += 1
			rmse_sum += rmse
			if rmse > max_rmse_scaled:
				max_rmse_scaled = rmse

			print_debug_info(t, projection, target.ravel(), diverged, rmse)

			if diverged:
				num_divergences += 1
				flush_buffer_to_cloud(buffer, t - len(buffer), cloud_data)

		model.partial_fit(input_scaled, target_scaled)

	flush_buffer_to_cloud(buffer, len(stream) - len(buffer), cloud_data)

	simulation_duration = round(time.time() - simulation_start, 3)
	avg_rmse_scaled = rmse_sum / num_divergence_checks

	simulation_stats = {
		"simulation_duration": simulation_duration,
		"num_divergence_checks": num_divergence_checks,
		"num_divergences": num_divergences,
		"avg_rmse_scaled": avg_rmse_scaled,
		"max_rmse_scaled": max_rmse_scaled,
	}

	cloud_data.finalize()
	return cloud_data, simulation_stats
