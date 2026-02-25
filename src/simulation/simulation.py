import random
import time
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from . import config as sim_config
from .logging import logger
from .types import Buffer, CloudData, Stats

DIVERGENCE_METRIC_FNS = {
	"mae": {
		"error": lambda stream_proj, buffer_proj: float(np.mean(np.abs(stream_proj - buffer_proj))),
		"per_var": lambda target, pred: np.mean(np.abs(target - pred), axis=0),
	},
	"rmse": {
		"error": lambda stream_proj, buffer_proj: float(np.sqrt(np.mean((stream_proj - buffer_proj) ** 2))),
		"per_var": lambda target, pred: np.sqrt(np.mean((target - pred) ** 2, axis=0)),
	},
}


def random_draw(i: int, k: int) -> bool:
	j = random.randint(0, i)
	return j <= k


def log_debug_info(
	t: int,
	prediction: np.ndarray,
	target: np.ndarray,
	diverged: bool,
	error: float,
) -> None:
	num_dims = min(sim_config.DEBUG_DIMS_DEFAULT, target.shape[0])
	metric = sim_config.DIVERGENCE_METRIC
	error_per_var = DIVERGENCE_METRIC_FNS[metric]["per_var"](target, prediction)

	logger.debug(f"t={t} | {metric} of buffer and stream projections (scaled): {error:.6f}")
	logger.debug(
		f"t={t} | Projection vs True vector (only first {num_dims} dimensions):\n"
		f"  Projection[:{num_dims}]: {np.round(prediction[0][:num_dims], 6)}\n"
		f"  True[:{num_dims}]: {np.round(target[:num_dims], 6)}\n"
		f"  {metric} per variable[:{num_dims}]: {np.round(error_per_var[:num_dims], 6)}"
	)
	if diverged:
		logger.info(f"t={t} | Projection divergence detected{3*'\n'}")
	else:
		logger.debug(f"t={t} | No divergence detected{3*'\n'}")


def compute_error(
	stream_projection_scaled: np.ndarray,
	buffer_projection_scaled: np.ndarray,
	metric: str,
) -> float:
	return DIVERGENCE_METRIC_FNS[metric]["error"](stream_projection_scaled, buffer_projection_scaled)


def check_projection_divergence(
	model: MultiOutputRegressor,
	buffer: Buffer,
	lags_p: int,
	stream_input_scaled: np.ndarray,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> Tuple[bool, float, np.ndarray]:
	buffer_input = np.array(buffer.last_n_values(lags_p)).flatten().reshape(1, -1)
	buffer_input_scaled = x_scaler.transform(buffer_input)

	buffer_projection_scaled = model.predict(buffer_input_scaled)
	stream_projection_scaled = model.predict(stream_input_scaled)

	error = compute_error(
		stream_projection_scaled,
		buffer_projection_scaled,
		sim_config.DIVERGENCE_METRIC,
	)

	buffer_projection = y_scaler.inverse_transform(buffer_projection_scaled)
	return error > sim_config.THRESHOLD_D, error, buffer_projection


def simulation(
	stream: np.ndarray,
	model: MultiOutputRegressor,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> Tuple[CloudData, Dict[str, Any]]:
	simulation_start = time.time()

	lags_p = sim_config.LAGS_P
	buffer_size_k = sim_config.BUFFER_SIZE_K

	buffer = Buffer(stream)
	cloud_data = CloudData(cloud=[], cloud_indices=[])

	stats = Stats()

	for t in range(lags_p + buffer_size_k, len(stream)):
		input = stream[t - lags_p : t].flatten().reshape(1, -1)
		target = stream[t].reshape(1, -1)

		if random_draw(t, buffer_size_k):
			buffer.update_buffer(t, target.ravel())

		x_scaler.partial_fit(input)
		y_scaler.partial_fit(target)

		input_scaled = x_scaler.transform(input)
		target_scaled = y_scaler.transform(target)

		if len(buffer) >= buffer_size_k:
			diverged, error, projection = check_projection_divergence(
				model, buffer, lags_p, input_scaled, x_scaler, y_scaler)

			if diverged:
				cloud_data.flush_buffer(buffer)

			stats.update_stats(error, diverged)

			log_debug_info(t, projection, target.ravel(), diverged, error)

		model.partial_fit(input_scaled, target_scaled)

	cloud_data.flush_buffer(buffer, finalize_cloud=True)
	simulation_stats = stats.finalize(simulation_start)

	return cloud_data, simulation_stats
