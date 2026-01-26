import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from .cli import parse_args
from . import config as sim_config
from .config import (
	CLOUD_FILENAME,
	DEBUG_DIMS_DEFAULT,
	EVAL_K_MAX_DEFAULT,
	EVAL_K_MIN_DEFAULT,
	CLUSTER_VIZ_DIRNAME,
	CONFIG_FILENAME,
	METRICS_FILENAME,
	SUMMARY_FILENAME,
	SIMULATIONS_ROOT_DIR,
	VIZ_K_DEFAULT,
)
from .data import load_dataset
from data_analysis.clustering import plot_full_vs_cloud
from evaluation import run_evaluation_option1_return_metrics
from .experiment_utils import (
	append_to_summary_csv,
	create_simulation_dir,
	get_git_info,
	logger,
	save_json,
	set_global_seed,
	setup_logging,
)
from .model import get_model_hyperparams, initialization, scaler_stats
from .cloud_storage import save_cloud_to_csv
from .simulation import simulation
from .structures import CloudData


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
	def setup_environment() -> None:
		run_dir = create_simulation_dir(SIMULATIONS_ROOT_DIR, args.p, args.k, args.d, args.seed)
		setup_logging(run_dir, debug=args.debug)

		logger.info(
			"Dataset: %s | p: %d | d: %s | k: %d | seed: %d",
			args.dataset,
			args.p,
			args.d,
			args.k,
			args.seed,
		)
		logger.info("Simulation directory: %s", run_dir)
		return None

	def load_stream() -> Tuple[np.ndarray, List[str], np.ndarray]:
		stream, columns, timestamps = load_dataset(args.dataset)
		logger.info("Loaded stream shape: %s", stream.shape)
		return stream, columns, timestamps

	def init_model(stream: np.ndarray) -> Tuple[Any, StandardScaler, StandardScaler, Dict[str, Any]]:
		x_scaler = StandardScaler()
		y_scaler = StandardScaler()
		model = initialization(stream, args.p, args.k, x_scaler, y_scaler, args.seed)
		model_hparams = get_model_hyperparams(model)
		return model, x_scaler, y_scaler, model_hparams

	setup_environment()
	stream, columns, timestamps = load_stream()
	model, x_scaler, y_scaler, model_hparams = init_model(stream)

	cloud_data, sim_stats = simulation(
		stream=stream,
		p=args.p,
		buffer_size_k=args.k,
		divergence_threshold=args.d,
		model=model,
		x_scaler=x_scaler,
		y_scaler=y_scaler,
		debug_dims=DEBUG_DIMS_DEFAULT,
	)

	cloud_data.columns = columns
	cloud_data.timestamps = timestamps

	logger.info("SIMULATION duration: %.3f sec", sim_stats["sim_duration_sec"])
	logger.info("Cloud stored: %d points", cloud_data.cloud.shape[0])
	logger.info("num_divergences: %d", sim_stats["num_divergences"])
	logger.info("avg_rmse_pred_diff_scaled: %s", sim_stats["avg_rmse_pred_diff_scaled"])
	logger.info("max_rmse_pred_diff_scaled: %s", sim_stats["max_rmse_pred_diff_scaled"])
	return SimulationRun(
		args=args,
		stream=stream,
		cloud_data=cloud_data,
		sim_stats=sim_stats,
		model_hparams=model_hparams,
		x_scaler=x_scaler,
		y_scaler=y_scaler,
	)


def save_cloud(cloud_data: CloudData) -> None:
	cloud_path = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	save_cloud_to_csv(
		cloud_data.cloud,
		cloud_data.columns,
		cloud_data.timestamps,
		cloud_data.cloud_indices,
		cloud_path,
	)
	logger.info("Saved %s: %s", CLOUD_FILENAME, cloud_path)


def save_clustering_plots(args) -> Dict[str, Any]:
	viz_out_dir = os.path.join(sim_config.RUN_DIR, CLUSTER_VIZ_DIRNAME)
	logger.info("Running data_analysis.clustering for visualization...")
	cloud_path = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	plot_paths = plot_full_vs_cloud(
		dataset_path=args.dataset,
		cloud_path=cloud_path,
		k=int(VIZ_K_DEFAULT),
		seed=int(args.seed),
		out_dir=viz_out_dir,
	)

	return {
		"out_dir": viz_out_dir,
		"k": int(VIZ_K_DEFAULT),
		"seed": int(args.seed),
		"plots": plot_paths,
	}


def save_metrics(simulation_run: SimulationRun) -> None:
	metrics = dict(simulation_run.metrics)
	metrics["simulation_duration_sec"] = float(simulation_run.sim_stats["sim_duration_sec"])
	metrics["run_dir"] = sim_config.RUN_DIR
	metrics["cloud_csv"] = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	metrics["sim_stats"] = simulation_run.sim_stats
	metrics["model_hyperparams"] = simulation_run.model_hparams
	metrics["x_scaler_stats"] = scaler_stats(simulation_run.x_scaler, "x_scaler", first_n=10)
	metrics["y_scaler_stats"] = scaler_stats(simulation_run.y_scaler, "y_scaler", first_n=10)
	metrics["viz"] = simulation_run.viz_info

	metrics_path = os.path.join(sim_config.RUN_DIR, METRICS_FILENAME)
	save_json(metrics_path, metrics)
	logger.info("Saved metrics.json: %s", metrics_path)


def save_config(simulation_run: SimulationRun) -> Dict[str, Any]:
	args_dict = vars(simulation_run.args).copy()
	command_line = " ".join([sys.executable] + sys.argv)
	git_info = get_git_info()

	config: Dict[str, Any] = {}
	config["command_line"] = command_line
	for key in ("k", "p", "d"):
		if key in args_dict:
			config[key] = args_dict.pop(key)
	for key, value in args_dict.items():
		config[key] = value
	config["run_dir"] = sim_config.RUN_DIR
	config["git"] = git_info

	config_path = os.path.join(sim_config.RUN_DIR, CONFIG_FILENAME)
	save_json(config_path, config, sort_keys=False)
	logger.info("Saved %s: %s", CONFIG_FILENAME, config_path)
	simulation_run.config = config
	return config


def append_to_summary(simulation_run: SimulationRun) -> None:
	summary_row = {
		"run_dir": sim_config.RUN_DIR,
		"dataset": simulation_run.args.dataset,
		"p": simulation_run.args.p,
		"buffer_k": simulation_run.args.k,
		"threshold_d": simulation_run.args.d,
		"seed": simulation_run.args.seed,
		"n_full": simulation_run.metrics.get("n_full", np.nan),
		"n_cloud": simulation_run.metrics.get("n_cloud", np.nan),
		"stored_fraction": simulation_run.metrics.get("stored_fraction", np.nan),
		"compression_factor": simulation_run.metrics.get("compression_factor", np.nan),
		"best_k": simulation_run.metrics.get("best_k", np.nan),
		"best_silhouette": simulation_run.metrics.get("best_silhouette", np.nan),
		"ari": simulation_run.metrics.get("ari", np.nan),
		"nmi": simulation_run.metrics.get("nmi", np.nan),
		"cluster_coverage": simulation_run.metrics.get("cluster_coverage", np.nan),
		"max_cluster_prop_diff": simulation_run.metrics.get("max_cluster_prop_diff", np.nan),
		"num_divergences": simulation_run.sim_stats.get("num_divergences", np.nan),
		"avg_rmse_pred_diff_scaled": simulation_run.sim_stats.get("avg_rmse_pred_diff_scaled", np.nan),
		"max_rmse_pred_diff_scaled": simulation_run.sim_stats.get("max_rmse_pred_diff_scaled", np.nan),
		"simulation_duration_sec": simulation_run.metrics.get("simulation_duration_sec", np.nan),
		"git_branch": simulation_run.config["git"].get("git_branch", None),
		"git_commit_sha": simulation_run.config["git"].get("git_commit_sha", None),
	}
	append_to_summary_csv(SIMULATIONS_ROOT_DIR, summary_row)
	logger.info("Appended to %s: %s", SUMMARY_FILENAME, os.path.join(SIMULATIONS_ROOT_DIR, SUMMARY_FILENAME))


def evaluate_simulation(args, stream: np.ndarray, cloud: np.ndarray) -> Dict[str, Any]:
	return run_evaluation_option1_return_metrics(
		stream=stream,
		cloud=cloud,
		k_min=EVAL_K_MIN_DEFAULT,
		k_max=EVAL_K_MAX_DEFAULT,
		seed=args.seed,
	)


def save_results(args, simulation_run: SimulationRun) -> None:
	save_cloud(simulation_run.cloud_data)
	simulation_run.viz_info = save_clustering_plots(args)

	save_metrics(simulation_run)

	save_config(simulation_run)

	append_to_summary(simulation_run)
	logger.info("DONE. Simulation saved in: %s", sim_config.RUN_DIR)


def main() -> None:
	args = parse_args()
	set_global_seed(args.seed)
	simulation_run = run_simulation(args)
	simulation_run.metrics = evaluate_simulation(args, simulation_run.stream, simulation_run.cloud_data.cloud)
	save_results(args, simulation_run)


if __name__ == "__main__":
	main()
