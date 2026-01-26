import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from .cli import parse_args
from .config import (
	DEBUG_DIMS_DEFAULT,
	EVAL_K_MAX_DEFAULT,
	EVAL_K_MIN_DEFAULT,
	SIMULATIONS_ROOT_DEFAULT,
	VIZ_DIRNAME,
	VIZ_K_DEFAULT,
	VIZ_SUBDIR_CLUSTERING,
)
from .data import load_dataset
from evaluation import run_evaluation_option1_return_metrics
from .logging_utils import (
	append_summary_csv,
	get_git_info,
	logger,
	make_simulation_dir,
	save_json,
	set_global_seed,
	setup_logging,
)
from .model import get_model_hyperparams, initialization, scaler_stats
from .saving import save_cloud_to_path
from .simulation import simulation


@dataclass
class SimulationRun:
	run_dir: str
	total_start: float
	original_stream: np.ndarray
	columns: List[str]
	timestamps: np.ndarray
	cloud: np.ndarray
	cloud_indices: List[int]
	sim_stats: Dict[str, Any]
	model_hparams: Dict[str, Any]
	x_scaler: StandardScaler
	y_scaler: StandardScaler


def run_simulation(
	args,
) -> SimulationRun:
	def setup_run() -> Tuple[str, float]:
		run_dir = make_simulation_dir(SIMULATIONS_ROOT_DEFAULT, args.p, args.k, args.d, args.seed)
		setup_logging(run_dir, debug=args.debug)
		total_start = time.time()

		logger.info(
			"Dataset: %s | p: %d | d: %s | k: %d | seed: %d",
			args.dataset,
			args.p,
			args.d,
			args.k,
			args.seed,
		)
		logger.info("Simulation directory: %s", run_dir)
		return run_dir, total_start

	def load_stream() -> Tuple[np.ndarray, List[str], np.ndarray]:
		original_stream, columns, timestamps = load_dataset(args.dataset)
		logger.info("Loaded stream shape: %s", original_stream.shape)
		return original_stream, columns, timestamps

	def init_model(original_stream: np.ndarray) -> Tuple[Any, StandardScaler, StandardScaler, Dict[str, Any]]:
		x_scaler = StandardScaler()
		y_scaler = StandardScaler()
		model = initialization(original_stream, args.p, args.k, x_scaler, y_scaler, args.seed)
		model_hparams = get_model_hyperparams(model)
		return model, x_scaler, y_scaler, model_hparams

	run_dir, total_start = setup_run()
	original_stream, columns, timestamps = load_stream()
	model, x_scaler, y_scaler, model_hparams = init_model(original_stream)

	cloud, cloud_indices, sim_stats = simulation(
		original_stream=original_stream,
		p=args.p,
		buffer_size_k=args.k,
		divergence_threshold=args.d,
		model=model,
		x_scaler=x_scaler,
		y_scaler=y_scaler,
		debug_dims=DEBUG_DIMS_DEFAULT,
	)

	logger.info("SIMULATION duration: %.3f sec", sim_stats["sim_duration_sec"])
	logger.info("Cloud stored: %d points", cloud.shape[0])
	logger.info("num_divergences: %d", sim_stats["num_divergences"])
	logger.info("avg_rmse_pred_diff_scaled: %s", sim_stats["avg_rmse_pred_diff_scaled"])
	logger.info("max_rmse_pred_diff_scaled: %s", sim_stats["max_rmse_pred_diff_scaled"])
	return SimulationRun(
		run_dir=run_dir,
		total_start=total_start,
		original_stream=original_stream,
		columns=columns,
		timestamps=timestamps,
		cloud=cloud,
		cloud_indices=cloud_indices,
		sim_stats=sim_stats,
		model_hparams=model_hparams,
		x_scaler=x_scaler,
		y_scaler=y_scaler,
	)


def save_cloud(
	run_dir: str,
	cloud: np.ndarray,
	columns: List[str],
	timestamps: np.ndarray,
	cloud_indices: List[int],
) -> str:
	cloud_path = os.path.join(run_dir, "cloud.csv")
	save_cloud_to_path(cloud, columns, timestamps, cloud_indices, cloud_path)
	logger.info("Saved cloud.csv: %s", cloud_path)
	return cloud_path


def evaluate_cloud(args, original_stream: np.ndarray, cloud: np.ndarray) -> Dict[str, Any]:
	return run_evaluation_option1_return_metrics(
		original_stream=original_stream,
		cloud=cloud,
		k_min=EVAL_K_MIN_DEFAULT,
		k_max=EVAL_K_MAX_DEFAULT,
		seed=args.seed,
	)


def plot_cloud_clusters(args, run_dir: str, cloud_path: str) -> Dict[str, Any]:
	viz_out_dir = os.path.join(run_dir, VIZ_DIRNAME, VIZ_SUBDIR_CLUSTERING)
	logger.info("Running data_analysis.clustering for visualization...")
	env = os.environ.copy()
	python_path = os.pathsep.join([p for p in sys.path if p])
	if env.get("PYTHONPATH"):
		env["PYTHONPATH"] = python_path + os.pathsep + env["PYTHONPATH"]
	else:
		env["PYTHONPATH"] = python_path
	subprocess.run(
		[
			sys.executable,
			"-m",
			"data_analysis.clustering",
			"--dataset",
			args.dataset,
			"--cloud",
			cloud_path,
			"--k",
			str(VIZ_K_DEFAULT),
			"--seed",
			str(args.seed),
			"--out_dir",
			viz_out_dir,
		],
		check=True,
		env=env,
	)

	return {
		"tool": "data_analysis.clustering",
		"out_dir": viz_out_dir,
		"k": int(VIZ_K_DEFAULT),
		"seed": int(args.seed),
	}


def save_metrics(
	run_dir: str,
	metrics: Dict[str, Any],
	cloud_path: str,
	total_runtime_sec: float,
	sim_stats: Dict[str, Any],
	model_hparams: Dict[str, Any],
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
	viz_info: Dict[str, Any],
) -> None:
	metrics = dict(metrics)
	metrics["simulation_duration_sec"] = float(sim_stats["sim_duration_sec"])
	metrics["total_runtime_sec"] = float(total_runtime_sec)
	metrics["run_dir"] = run_dir
	metrics["cloud_csv"] = cloud_path
	metrics["sim_stats"] = sim_stats
	metrics["model_hyperparams"] = model_hparams
	metrics["x_scaler_stats"] = scaler_stats(x_scaler, "x_scaler", first_n=10)
	metrics["y_scaler_stats"] = scaler_stats(y_scaler, "y_scaler", first_n=10)
	metrics["viz"] = viz_info

	metrics_path = os.path.join(run_dir, "metrics.json")
	save_json(metrics_path, metrics)
	logger.info("Saved metrics.json: %s", metrics_path)


def save_config(args, run_dir: str) -> Dict[str, Any]:
	args_dict = vars(args).copy()
	command_line = " ".join([sys.executable] + sys.argv)
	git_info = get_git_info()

	config: Dict[str, Any] = {}
	config["command_line"] = command_line
	for key in ("k", "p", "d"):
		if key in args_dict:
			config[key] = args_dict.pop(key)
	for key, value in args_dict.items():
		config[key] = value
	config["run_dir"] = run_dir
	config["git"] = git_info

	config_path = os.path.join(run_dir, "config.json")
	save_json(config_path, config, sort_keys=False)
	logger.info("Saved config.json: %s", config_path)
	return config


def append_summary(args, run_dir: str, metrics: Dict[str, Any], sim_stats: Dict[str, Any], config: Dict[str, Any]) -> None:
	summary_row = {
		"run_dir": run_dir,
		"dataset": args.dataset,
		"p": args.p,
		"buffer_k": args.k,
		"threshold_d": args.d,
		"seed": args.seed,
		"n_full": metrics.get("n_full", np.nan),
		"n_cloud": metrics.get("n_cloud", np.nan),
		"stored_fraction": metrics.get("stored_fraction", np.nan),
		"compression_factor": metrics.get("compression_factor", np.nan),
		"best_k": metrics.get("best_k", np.nan),
		"best_silhouette": metrics.get("best_silhouette", np.nan),
		"ari": metrics.get("ari", np.nan),
		"nmi": metrics.get("nmi", np.nan),
		"cluster_coverage": metrics.get("cluster_coverage", np.nan),
		"max_cluster_prop_diff": metrics.get("max_cluster_prop_diff", np.nan),
		"num_divergences": sim_stats.get("num_divergences", np.nan),
		"avg_rmse_pred_diff_scaled": sim_stats.get("avg_rmse_pred_diff_scaled", np.nan),
		"max_rmse_pred_diff_scaled": sim_stats.get("max_rmse_pred_diff_scaled", np.nan),
		"simulation_duration_sec": metrics.get("simulation_duration_sec", np.nan),
		"total_runtime_sec": metrics.get("total_runtime_sec", np.nan),
		"git_branch": config["git"].get("git_branch", None),
		"git_commit_sha": config["git"].get("git_commit_sha", None),
	}
	append_summary_csv(SIMULATIONS_ROOT_DEFAULT, summary_row)
	logger.info("Appended to summary.csv: %s", os.path.join(SIMULATIONS_ROOT_DEFAULT, "summary.csv"))


def log_total_runtime(total_start: float) -> float:
	total_runtime_sec = float(round(time.time() - total_start, 3))
	logger.info("TOTAL runtime: %.3f sec", total_runtime_sec)
	return total_runtime_sec


def save_results(args, simulation_run: SimulationRun) -> None:
	cloud_path = save_cloud(
		simulation_run.run_dir,
		simulation_run.cloud,
		simulation_run.columns,
		simulation_run.timestamps,
		simulation_run.cloud_indices,
	)
	metrics = evaluate_cloud(args, simulation_run.original_stream, simulation_run.cloud)
	viz_info = plot_cloud_clusters(args, simulation_run.run_dir, cloud_path)
	total_runtime_sec = log_total_runtime(simulation_run.total_start)

	save_metrics(
		run_dir=simulation_run.run_dir,
		metrics=metrics,
		cloud_path=cloud_path,
		total_runtime_sec=total_runtime_sec,
		sim_stats=simulation_run.sim_stats,
		model_hparams=simulation_run.model_hparams,
		x_scaler=simulation_run.x_scaler,
		y_scaler=simulation_run.y_scaler,
		viz_info=viz_info,
	)

	config = save_config(args, simulation_run.run_dir)

	append_summary(args, simulation_run.run_dir, metrics, simulation_run.sim_stats, config)
	logger.info("DONE. Simulation saved in: %s", simulation_run.run_dir)


def main() -> None:
	args = parse_args()
	set_global_seed(args.seed)
	simulation_run = run_simulation(args)
	save_results(args, simulation_run)


if __name__ == "__main__":
	main()
