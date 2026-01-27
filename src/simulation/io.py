import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as sim_config
from .config import (
	CLUSTER_VIZ_DIRNAME,
	CLOUD_FILENAME,
	CONFIG_FILENAME,
	METRICS_FILENAME,
	SEED,
	SIMULATIONS_ROOT_DIR,
	SUMMARY_FILENAME,
)
from .model import scaler_stats

if TYPE_CHECKING:
	from .simulation import CloudData

LOGGER_NAME = "run_simulation"
logger = logging.getLogger(LOGGER_NAME)

def create_simulation_dir(p: int, k: int, d: float) -> str:
	os.makedirs(SIMULATIONS_ROOT_DIR, exist_ok=True)

	ts = datetime.now().strftime("%Y_%m_%d_%H%M%S")
	base_tag = f"p{p}_k{k}_d{int(d)}_seed{SEED}"
	run_name = f"{ts}_{base_tag}"

	run_dir = os.path.join(SIMULATIONS_ROOT_DIR, run_name)
	os.makedirs(run_dir, exist_ok=True)
	os.makedirs(os.path.join(run_dir, CLUSTER_VIZ_DIRNAME), exist_ok=True)

	sim_config.RUN_DIR = run_dir
	return run_dir


def setup_logging(run_dir: str, debug: bool = False) -> logging.Logger:
	level = logging.DEBUG if debug else logging.INFO
	logger.setLevel(level)
	logger.handlers.clear()

	log_path = os.path.join(run_dir, "run.log")

	fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

	fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
	fh.setFormatter(fmt)
	fh.setLevel(level)

	sh = logging.StreamHandler()
	sh.setFormatter(fmt)
	sh.setLevel(level)

	logger.addHandler(fh)
	logger.addHandler(sh)
	logger.info(f"Logging to: {log_path}")
	return logger


def setup_environment(args: Any) -> str:
	run_dir = create_simulation_dir(args.p, args.k, args.d)
	setup_logging(run_dir, debug=args.debug)
	logger.info(
		f"Dataset: {args.dataset} | p: {args.p} | d: {args.d} | k: {args.k} | seed: {SEED}"
	)
	logger.info(f"Simulation directory: {run_dir}")
	return run_dir


def save_json(path: str, obj: Dict[str, Any], sort_keys: bool = True) -> None:
	with open(path, "w", encoding="utf-8") as f:
		json.dump(obj, f, indent=2, sort_keys=sort_keys, default=str)


def append_to_summary_csv(row: Dict[str, Any]) -> None:
	summary_path = os.path.join(SIMULATIONS_ROOT_DIR, SUMMARY_FILENAME)
	df_row = pd.DataFrame([row])
	if not os.path.exists(summary_path):
		df_row.to_csv(summary_path, index=False)
		return
	df_row.to_csv(summary_path, mode="a", header=False, index=False)


def get_git_info() -> Dict[str, Any]:
	def run(cmd: List[str]) -> str:
		return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()

	try:
		branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
		commit = run(["git", "rev-parse", "HEAD"])
		msg = run(["git", "log", "-1", "--pretty=%s"])
		return {
			"git_branch": branch,
			"git_commit_sha": commit,
			"git_commit_msg": msg,
		}
	except Exception:
		return {
			"git_branch": None,
			"git_commit_sha": None,
			"git_commit_msg": None,
		}


def load_dataset(path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	df = pd.read_csv(path, parse_dates=[" TIMESTAMP"])

	timestamps = df[" TIMESTAMP"].to_numpy()
	df = df.drop(columns=[" TIMESTAMP"])

	columns = list(df.columns)
	return df.to_numpy(), columns, timestamps


def load_stream(dataset_path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	stream, columns, timestamps = load_dataset(dataset_path)
	logger.info(f"Loaded stream shape: {stream.shape}")
	return stream, columns, timestamps


def save_cloud_to_csv(
	cloud: np.ndarray,
	columns: List[str],
	timestamps: np.ndarray,
	cloud_indices: List[int],
	out_path: str,
) -> None:
	df = pd.DataFrame(cloud, columns=columns)
	df["TIMESTAMP"] = timestamps[cloud_indices]
	df.to_csv(out_path, index=False)


def save_clustering_plots(args: Any, k: int) -> Dict[str, Any]:
	from visualization.clustering import plot_stream_vs_cloud

	viz_out_dir = os.path.join(sim_config.RUN_DIR, CLUSTER_VIZ_DIRNAME)
	logger.info(f"Running visualization.clustering for visualization...")
	cloud_path = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	plot_paths = plot_stream_vs_cloud(
		dataset_path=args.dataset,
		cloud_path=cloud_path,
		k=int(k),
		out_dir=viz_out_dir,
	)
	return {
		"out_dir": viz_out_dir,
		"k": int(k),
		"seed": int(SEED),
		"plots": plot_paths,
	}


def save_cloud(cloud_data: "CloudData") -> None:
	cloud_path = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	save_cloud_to_csv(
		cloud_data.cloud,
		cloud_data.columns,
		cloud_data.timestamps,
		cloud_data.cloud_indices,
		cloud_path,
	)
	logger.info(f"Saved {CLOUD_FILENAME}: {cloud_path}")


def save_metrics(simulation_run: Any) -> None:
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
	logger.info(f"Saved {METRICS_FILENAME}: {metrics_path}")


def save_config(simulation_run: Any) -> Dict[str, Any]:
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
	logger.info(f"Saved {CONFIG_FILENAME}: {config_path}")
	simulation_run.config = config
	return config


def append_to_summary(simulation_run: Any) -> None:
	summary_row = {
		"run_dir": sim_config.RUN_DIR,
		"dataset": simulation_run.args.dataset,
		"p": simulation_run.args.p,
		"buffer_k": simulation_run.args.k,
		"threshold_d": simulation_run.args.d,
		"seed": SEED,
		"n_stream": simulation_run.metrics.get("n_stream", np.nan),
		"n_cloud": simulation_run.metrics.get("n_cloud", np.nan),
		"stored_fraction": simulation_run.metrics.get("stored_fraction", np.nan),
		"compression_factor": simulation_run.metrics.get("compression_factor", np.nan),
		"selected_k": simulation_run.metrics.get("selected_k", np.nan),
		"silhouette_score": simulation_run.metrics.get("silhouette_score", np.nan),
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
	append_to_summary_csv(summary_row)
	logger.info(
		f"Appended to {SUMMARY_FILENAME}: "
		f"{os.path.join(SIMULATIONS_ROOT_DIR, SUMMARY_FILENAME)}"
	)
