import logging
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler


def random_draw(i: int, k: int) -> bool:
    j = random.randint(0, i)
    return j <= k


def update_buffer(
	buffer: List[np.ndarray],
	target: np.ndarray,
	buffer_size_k: int,
	logger: logging.Logger,
) -> None:
	if len(buffer) == buffer_size_k:
		logger.debug("pop buffer")
		buffer.pop(0)
	buffer.append(target)


def print_debug_info(
    logger: logging.Logger,
    t: int,
    prediction: np.ndarray,
    target: np.ndarray,
    diverged: bool,
    num_dims: int,
) -> int:
	rmse_per_var = np.sqrt(np.mean((target - prediction) ** 2, axis=0))
	logger.debug("t=%d -> pred(raw units): %s", t, np.round(prediction[0][:num_dims], 6))
	logger.debug("t=%d -> true(raw units): %s", t, np.round(target[:num_dims], 6))
	if diverged:
		logger.info("t=%d -> divergence detected", t)
	logger.debug("t=%d -> RMSE(raw units): %s\n", t, np.round(rmse_per_var[:num_dims], 6))
	return 1 if diverged else 0


def check_divergence(
    model: MultiOutputRegressor,
    buffer: List[np.ndarray],
    p: int,
    stream_input_scaled: np.ndarray,
    threshold: float,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    logger: logging.Logger,
) -> Tuple[bool, float, np.ndarray]:
    if len(buffer) < p:
        raise ValueError(f"Buffer has {len(buffer)} points, but p={p}. Need at least p points.")

    buffer_input_raw = np.array(buffer[-p:]).flatten().reshape(1, -1)
    buffer_input_scaled = x_scaler.transform(buffer_input_raw)

    buffer_pred_scaled = model.predict(buffer_input_scaled)
    stream_pred_scaled = model.predict(stream_input_scaled)

	rmse = float(np.sqrt(np.mean((stream_pred_scaled - buffer_pred_scaled) ** 2)))
	logger.debug("rmse(scaled-space between preds): %s", rmse)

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
    debug_dims: int,
    logger: logging.Logger,
) -> Tuple[np.ndarray, List[int], float, Dict[str, Any]]:
    """
    Returns:
    - cloud, cloud_indices
    - simulation_duration_sec
    - sim_stats: num_divergences, avg_rmse_pred_diff_scaled, max_rmse_pred_diff_scaled
    """
    sim_start = time.time()

    buffer = list(original_stream[:buffer_size_k])
    cloud: List[np.ndarray] = []
    cloud_indices: List[int] = []

    num_divergences = 0
    rmse_sum = 0.0
    rmse_count = 0
    rmse_max = 0.0

    for t in range(p + buffer_size_k, len(original_stream)):
        input_raw = original_stream[t - p : t].flatten().reshape(1, -1)
        target_raw = original_stream[t].reshape(1, -1)
        target_flat = original_stream[t]

        if random_draw(t, buffer_size_k):
            update_buffer(buffer, target_flat, buffer_size_k, logger)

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
                logger=logger,
            )

            rmse_sum += rmse
            rmse_count += 1
            if rmse > rmse_max:
                rmse_max = rmse

            print_debug_info(
                logger=logger,
                t=t,
                prediction=prediction,
                target=target_flat,
                diverged=diverged,
                num_dims=min(debug_dims, target_flat.shape[0]),
            )

			if diverged:
				num_divergences += 1
				flush_buffer_to_cloud(buffer, t - len(buffer), cloud, cloud_indices)
			else:
				logger.debug("t=%d -> no divergence\n", t)

        model.partial_fit(input_scaled, target_scaled)

    flush_buffer_to_cloud(buffer, len(original_stream) - len(buffer), cloud, cloud_indices)

    sim_dur = float(round(time.time() - sim_start, 3))
    avg_rmse = float(rmse_sum / rmse_count) if rmse_count > 0 else float("nan")

    sim_stats = {
        "num_divergences": int(num_divergences),
        "avg_rmse_pred_diff_scaled": float(avg_rmse),
        "max_rmse_pred_diff_scaled": float(rmse_max),
        "rmse_count": int(rmse_count),
    }

    return np.array(cloud), cloud_indices, sim_dur, sim_stats
