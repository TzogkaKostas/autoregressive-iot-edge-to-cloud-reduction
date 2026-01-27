from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import config as sim_config
from .config import CLUSTER_K, enable_reproducibility, parse_args
from .io import (
	append_to_summary,
	load_stream,
	logger,
	save_cloud,
	save_clustering_plots,
	save_config,
	save_metrics,
	setup_environment,
)
from .model import init_model
from .simulation import CloudData, simulation
from evaluation.evaluation import run_evaluation as evaluate_simulation


@dataclass
class SimulationRun:
	args: Any
	stream: np.ndarray
	cloud_data: CloudData
	sim_stats: Dict[str, Any]
	model_hparams: Dict[str, Any]
	x_scaler: StandardScaler
	y_scaler: StandardScaler
	metrics: Optional[Dict[str, Any]] = None
	viz_info: Optional[Dict[str, Any]] = None
	config: Optional[Dict[str, Any]] = None


def run_simulation(
	args,
) -> SimulationRun:
	setup_environment(args)
	stream, columns, timestamps = load_stream(args.dataset)
	model, x_scaler, y_scaler, model_hparams = init_model(stream, args.p, args.k)

	cloud_data, sim_stats = simulation(
		stream,
		args.p,
		args.k,
		args.d,
		model,
		x_scaler,
		y_scaler,
	)

	cloud_data.columns = columns
	cloud_data.timestamps = timestamps

	logger.info(f"SIMULATION duration: {sim_stats['sim_duration_sec']:.3f} sec")
	logger.info(f"Cloud stored: {cloud_data.cloud.shape[0]} points")
	logger.info(f"num_divergences: {sim_stats['num_divergences']}")
	logger.info(f"avg_rmse_pred_diff_scaled: {sim_stats['avg_rmse_pred_diff_scaled']}")
	logger.info(f"max_rmse_pred_diff_scaled: {sim_stats['max_rmse_pred_diff_scaled']}")
	return SimulationRun(
		args,
		stream,
		cloud_data,
		sim_stats,
		model_hparams,
		x_scaler,
		y_scaler,
	)


def save_results(args, simulation_run: SimulationRun) -> None:
	save_cloud(simulation_run.cloud_data)
	selected_k = int(simulation_run.metrics.get("selected_k", CLUSTER_K))
	if selected_k <= 1:
		logger.info(f"Skipping clustering plots: invalid K={selected_k}")
		simulation_run.viz_info = {
			"skipped": True,
			"reason": f"invalid_k_{selected_k}",
			"k": selected_k,
		}
	else:
		simulation_run.viz_info = save_clustering_plots(args, selected_k)

	save_metrics(simulation_run)

	save_config(simulation_run)

	append_to_summary(simulation_run)
	logger.info(f"DONE. Simulation saved in: {sim_config.RUN_DIR}")


def main() -> None:
	args = parse_args()
	enable_reproducibility()
	simulation_run = run_simulation(args)
	simulation_run.metrics = evaluate_simulation(
		simulation_run.stream,
		simulation_run.cloud_data.cloud,
	)
	save_results(args, simulation_run)


if __name__ == "__main__":
	main()
