import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as sim_config
from .config import (
	CLUSTER_VIZ_DIRNAME,
	CLOUD_FILENAME,
	CONFIG_FILENAME,
	RUN_INFO_FILENAME,
	SEED,
	SIMULATIONS_DIR,
	SUMMARY_FILENAME,
)
from .logging import logger, setup_logging
from .types import CloudData, DataCol


def create_simulation_dir(p: int, k: int, d: float) -> str:
	os.makedirs(SIMULATIONS_DIR, exist_ok=True)

	ts = datetime.now().strftime("%Y_%m_%d_%H%M%S")
	base_tag = f"p{p}_k{k}_d{int(d)}_seed{SEED}"
	run_name = f"{ts}_{base_tag}"

	run_dir = os.path.join(SIMULATIONS_DIR, run_name)
	os.makedirs(run_dir, exist_ok=True)
	os.makedirs(os.path.join(run_dir, CLUSTER_VIZ_DIRNAME), exist_ok=True)

	sim_config.RUN_DIR = run_dir
	return run_dir


def setup_environment(args: Any) -> str:
	run_dir = create_simulation_dir(args.p, args.k, args.d)

	setup_logging(run_dir, debug=args.debug)

	logger.info(f"Dataset: {args.dataset} | p: {args.p} | d: {args.d} | k: {args.k} | seed: {SEED}")
	logger.info(f"Simulation directory: {run_dir}")
	return run_dir


def save_json(path: str, obj: Dict[str, Any], sort_keys: bool = True) -> None:
	with open(path, "w", encoding="utf-8") as f:
		json.dump(obj, f, indent=2, sort_keys=sort_keys, default=str)


def append_to_summary_csv(row: Dict[str, Any]) -> None:
	summary_path = os.path.join(SIMULATIONS_DIR, SUMMARY_FILENAME)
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
	df = pd.read_csv(path)
	df.columns = df.columns.str.strip()

	timestamps = df[DataCol.TIMESTAMP].to_numpy()
	df = df[sim_config.SIMULATION_USED_COLUMNS]

	return df.to_numpy(), list(df.columns), timestamps


def load_stream(dataset_path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	stream, columns, timestamps = load_dataset(dataset_path)

	logger.info(f"Loaded stream shape: {stream.shape}")
	return stream, columns, timestamps


def save_cloud_to_csv(
	cloud: np.ndarray,
	columns: List[str],
	timestamps: np.ndarray,
	out_path: str,
) -> None:
	df = pd.DataFrame(cloud, columns=columns)
	df[DataCol.TIMESTAMP] = timestamps
	df.to_csv(out_path, index=False)


def save_cloud(cloud_data: CloudData) -> None:
	cloud_path = os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME)
	save_cloud_to_csv(
		cloud_data.cloud,
		cloud_data.columns,
		cloud_data.timestamps,
		cloud_path,
	)
	logger.debug(f"Cloud saved in {cloud_path}")


def save_clustering_plots(simulation_run: Any) -> Dict[str, Any]:
	from visualization.clustering import create_clustering_plots

	plot_paths = create_clustering_plots(simulation_run.stream, simulation_run.cloud_data.cloud)

	return {
		"clustering_k": int(sim_config.CLUSTER_K),
		"plots": plot_paths,
	}


def save_metrics(simulation_run: Any) -> None:
	metrics: Dict[str, Any] = {
		"simulation_duration_sec": float(simulation_run.sim_stats["simulation_duration"]),
		"sim_stats": simulation_run.sim_stats,
		"selected_k": simulation_run.metrics.get("selected_k"),
		"ARI": simulation_run.metrics.get("ari"),
		"NMI": simulation_run.metrics.get("nmi"),
		"n_stream": simulation_run.metrics.get("n_stream"),
		"n_cloud": simulation_run.metrics.get("n_cloud"),
		"stored_fraction": simulation_run.metrics.get("stored_fraction"),
		"stream_props": simulation_run.metrics.get("stream_props"),
		"cloud_props": simulation_run.metrics.get("cloud_props"),
		"cloud_cluster_coverage": simulation_run.metrics.get("cloud_cluster_coverage"),
		"silhouette_score": simulation_run.metrics.get("silhouette_score"),
		"run_dir": sim_config.RUN_DIR,
		"cloud_csv": os.path.join(sim_config.RUN_DIR, CLOUD_FILENAME),
		"model_hyperparams": simulation_run.model_hparams,
		"viz_info": simulation_run.viz_info,
		"git": get_git_info(),
		"command_line": " ".join([sys.executable] + sys.argv),
	}

	metrics_path = os.path.join(sim_config.RUN_DIR, RUN_INFO_FILENAME)
	save_json(metrics_path, metrics, sort_keys=False)

	logger.debug(f"Run info saved in {metrics_path}")


def save_config(simulation_run: Any) -> Dict[str, Any]:
	args_dict = vars(simulation_run.args).copy()

	config: Dict[str, Any] = {}

	config["buffer_size_k"] = args_dict.pop("k", None)
	config["lags_p"] = args_dict.pop("p", None)
	config["threshold_d"] = args_dict.pop("d", None)
	config["dataset"] = args_dict.pop("dataset", None)
	config["seed"] = sim_config.SEED
	config["used_columns"] = sim_config.SIMULATION_USED_COLUMNS
	for key, value in args_dict.items():
		config[key] = value

	config_path = os.path.join(sim_config.RUN_DIR, CONFIG_FILENAME)
	save_json(config_path, config, sort_keys=False)

	simulation_run.config = config

	logger.debug(f"Config saved in {config_path}")

	return config


def append_to_summary(simulation_run: Any) -> None:
	git_info = get_git_info()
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
		"selected_k": simulation_run.metrics.get("selected_k", np.nan),
		"silhouette_score": simulation_run.metrics.get("silhouette_score", np.nan),
		"ari": simulation_run.metrics.get("ari", np.nan),
		"nmi": simulation_run.metrics.get("nmi", np.nan),
		"cloud_cluster_coverage": simulation_run.metrics.get("cloud_cluster_coverage", np.nan),
		"num_divergence_checks": simulation_run.sim_stats.get("num_divergence_checks", np.nan),
		"num_divergences": simulation_run.sim_stats.get("num_divergences", np.nan),
		"avg_rmse_scaled": simulation_run.sim_stats.get("avg_rmse_scaled", np.nan),
		"max_rmse_scaled": simulation_run.sim_stats.get("max_rmse_scaled", np.nan),
		"simulation_duration_sec": simulation_run.metrics.get("simulation_duration_sec", np.nan),
		"git_branch": git_info.get("git_branch", None),
		"git_commit_sha": git_info.get("git_commit_sha", None),
	}

	append_to_summary_csv(summary_row)

	logger.debug(f"Appended results to {os.path.join(SIMULATIONS_DIR, SUMMARY_FILENAME)}")
