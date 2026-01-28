from . import config as sim_config
from .config import CLUSTER_K, enable_reproducibility, parse_args
from .io import (
	append_to_summary,
	load_stream,
	save_cloud,
	save_clustering_plots,
	save_config,
	save_metrics,
	setup_environment,
)
from .logging import logger
from .model import init_model
from .simulation import simulation
from .types import SimulationRun
from evaluation.evaluation import evaluate_simulation


def run_simulation(
	args,
) -> SimulationRun:
	setup_environment(args)
	stream, columns, timestamps = load_stream(args.dataset)
	model, x_scaler, y_scaler, model_hparams = init_model(stream, args.p, args.k)

	cloud_data, simulation_stats = simulation(stream, args.p, args.k, args.d, model, x_scaler, y_scaler)

	cloud_data.columns = columns
	cloud_data.timestamps = timestamps[cloud_data.cloud_indices]

	duration_sec = simulation_stats["simulation_duration"]
	logger.info(f"Simulation duration: {duration_sec:.3f} secs ({duration_sec / 60:.3f} mins)")
	logger.info(f"Data points stored in Cloud: {cloud_data.cloud.shape[0]}")
	logger.info(f"Number of divergences: {simulation_stats['num_divergences']}")
	logger.info(f"Average RMSE of projections (scaled): {simulation_stats['avg_rmse_scaled']:.6f}")
	logger.info(f"Maximum RMSE of projections (scaled): {simulation_stats['max_rmse_scaled']:.6f}")

	return SimulationRun(args, stream, cloud_data, simulation_stats, model_hparams, x_scaler, y_scaler)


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
	simulation_run.metrics = evaluate_simulation(simulation_run.stream, simulation_run.cloud_data.cloud)
	save_results(args, simulation_run)


if __name__ == "__main__":
	main()
