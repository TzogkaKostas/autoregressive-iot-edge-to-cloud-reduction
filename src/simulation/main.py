from . import config as sim_config
from .io import (
	append_to_summary,
	load_configuration,
	load_stream,
	save_cloud,
	save_clustering_plots,
	save_config,
	save_simulation_run_info,
	setup_environment,
)
from .logging import logger
from .model import init_model
from .simulation import simulation
from .types import SimulationRun
from evaluation.evaluation import evaluate_simulation


def enable_reproducibility() -> None:
	import os
	import random
	import numpy as np

	random.seed(sim_config.SEED)
	np.random.seed(sim_config.SEED)
	os.environ["PYTHONHASHSEED"] = str(sim_config.SEED)


def run_simulation() -> SimulationRun:
	stream, columns, timestamps = load_stream()
	model, x_scaler, y_scaler, model_hparams = init_model(stream)

	cloud_data, simulation_stats = simulation(stream, model, x_scaler, y_scaler)

	cloud_data.columns = columns
	cloud_data.timestamps = timestamps[cloud_data.cloud_indices]

	duration_sec = simulation_stats["simulation_duration"]
	logger.info("==================== SIMULATION FINISHED ====================")
	logger.info("")
	logger.info("==================== SIMULATION STATS ====================")
	logger.info(f"Simulation duration: {duration_sec:.3f} secs ({duration_sec / 60:.3f} mins)")
	logger.info(f"Data points stored in Cloud: {cloud_data.cloud.shape[0]}")
	logger.info(f"Number of checks for projection divergence: {simulation_stats['num_divergence_checks']}")
	logger.info(f"Number of projection divergences: {simulation_stats['num_divergences']}")
	logger.info(f"Average {sim_config.DIVERGENCE_METRIC} of projections (scaled): {simulation_stats['error_avg']:.6f}")
	logger.info(f"Maximum {sim_config.DIVERGENCE_METRIC} of projections (scaled): {simulation_stats['error_max']:.6f}")
	logger.info("")

	return SimulationRun(stream, cloud_data, simulation_stats, model_hparams, x_scaler, y_scaler)


def save_results(simulation_run: SimulationRun) -> None:
	logger.info("==================== SAVING RESULTS ====================")
	save_cloud(simulation_run.cloud_data)

	simulation_run.viz_info = save_clustering_plots(simulation_run)

	save_simulation_run_info(simulation_run)

	save_config()

	append_to_summary(simulation_run)

	logger.info(f"All results saved in {sim_config.RUN_DIR}")


def main() -> None:
	load_configuration()

	enable_reproducibility()

	setup_environment()

	simulation_run = run_simulation()

	simulation_run.metrics = evaluate_simulation(simulation_run.stream, simulation_run.cloud_data.cloud)

	save_results(simulation_run)


if __name__ == "__main__":
	main()
