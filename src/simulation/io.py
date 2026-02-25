import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as sim_config
from .config import load_config_file, parse_args
from .logging import logger, setup_logging
from .types import CloudData, DataCol, SimulationRun


def create_simulation_dir() -> str:
	os.makedirs(sim_config.SIMULATIONS_DIR, exist_ok=True)

	datetime_tag = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
	feature_count = len(sim_config.SIMULATION_USED_COLUMNS)
	total_cols = len(DataCol.get_columns())
	features_tag = f"F{feature_count}" if feature_count != total_cols else "Fall"
	base_tag = (
		f"p{sim_config.LAGS_P}_k{sim_config.BUFFER_SIZE_K}_"
		f"d{int(sim_config.THRESHOLD_D)}_{features_tag}_seed{sim_config.SEED}"
	)
	run_dir = os.path.join(sim_config.SIMULATIONS_DIR, datetime_tag, base_tag)
	os.makedirs(run_dir, exist_ok=True)
	os.makedirs(os.path.join(run_dir, sim_config.CLUSTER_VIZ_DIRNAME), exist_ok=True)

	sim_config.RUN_DIR = run_dir
	return run_dir


def setup_environment() -> str:
	run_dir = create_simulation_dir()

	setup_logging(run_dir, debug=sim_config.DEBUG)

	if sim_config.BUFFER_SIZE_K <= sim_config.LAGS_P:
		raise ValueError(
			f"BUFFER_SIZE_K must be > LAGS_P (k={sim_config.BUFFER_SIZE_K}, p={sim_config.LAGS_P})"
		)

	logger.info(
		f"Dataset: {sim_config.DATASET} | p: {sim_config.LAGS_P} | "
		f"d: {sim_config.THRESHOLD_D} | k: {sim_config.BUFFER_SIZE_K} | seed: {sim_config.SEED} | "
		f"scaling: {sim_config.SCALING} | metric: {sim_config.DIVERGENCE_METRIC}"
	)
	logger.info(f"Simulation directory: {run_dir}")
	return run_dir


def save_json(path: str, obj: Dict[str, Any]) -> None:
	with open(path, "w", encoding="utf-8") as f:
		json.dump(obj, f, indent=2, default=str)


def append_to_summary_csv(row: Dict[str, Any]) -> str:
	summary_path = os.path.join(sim_config.SIMULATIONS_DIR, sim_config.SUMMARY_FILENAME)
	df_row = pd.DataFrame([row])
	if not os.path.exists(summary_path):
		df_row.to_csv(summary_path, index=False)
		return summary_path
	df_row.to_csv(summary_path, mode="a", header=False, index=False)
	return summary_path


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


def load_dataset() -> Tuple[np.ndarray, List[str], np.ndarray]:
	df = pd.read_csv(sim_config.DATASET)
	df.columns = df.columns.str.strip()
	used_columns = [
		col.value if isinstance(col, DataCol) else col for col in sim_config.SIMULATION_USED_COLUMNS
	]
	if set(used_columns) != set(DataCol.get_columns()):
		logger.info(f"Using only columns ({len(used_columns)}): {used_columns}")

	timestamps = df[DataCol.TIMESTAMP].to_numpy()
	df = df[sim_config.SIMULATION_USED_COLUMNS]

	return df.to_numpy(), list(df.columns), timestamps


def load_stream() -> Tuple[np.ndarray, List[str], np.ndarray]:
	stream, columns, timestamps = load_dataset()

	logger.info(f"Loaded stream shape: {stream.shape}")
	return stream, columns, timestamps


def load_configuration() -> None:
	args = parse_args()
	load_config_file(args.config)

	fast_enabled = args.fast or sim_config.FAST
	dataset_override = sim_config.DATASET_CROPPED if fast_enabled else args.dataset
	overrides = {
		"DATASET": dataset_override,
		"LAGS_P": args.p,
		"BUFFER_SIZE_K": args.k,
		"THRESHOLD_D": args.d,
		"SEED": args.seed,
		"DEBUG": args.debug,
		"FAST": fast_enabled,
	}
	for key, value in overrides.items():
		if value is not None:
			sim_config._CONFIG[key] = value
			setattr(sim_config, key, value)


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
	cloud_path = os.path.join(sim_config.RUN_DIR, sim_config.CLOUD_FILENAME)
	save_cloud_to_csv(
		cloud_data.cloud,
		cloud_data.columns,
		cloud_data.timestamps,
		cloud_path,
	)
	logger.debug(f"Cloud saved in {cloud_path}")


def save_clustering_plots(simulation_run: SimulationRun) -> Dict[str, Any]:
	from visualization.clustering import create_clustering_plots

	plot_paths = create_clustering_plots(simulation_run.stream, simulation_run.cloud_data.cloud)

	return {
		"clustering_k": int(sim_config.CLUSTER_K),
		"plots": plot_paths,
	}


def save_simulation_run_info(simulation_run: SimulationRun) -> None:
	metrics: Dict[str, Any] = {
		"simulation_stats": simulation_run.sim_stats,
		"evaluation": {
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
		},
		"model_hyperparams": simulation_run.model_hparams,
		"run_dir": sim_config.RUN_DIR,
		"cloud_path": os.path.join(sim_config.RUN_DIR, sim_config.CLOUD_FILENAME),
		"viz_info": simulation_run.viz_info,
		"git": get_git_info(),
		"command_line": " ".join([sys.executable] + sys.argv),
	}

	metrics_path = os.path.join(sim_config.RUN_DIR, sim_config.RUN_INFO_FILENAME)
	save_json(metrics_path, metrics)

	logger.debug(f"Run info saved in {metrics_path}")


def save_config() -> None:
	config_path = os.path.join(sim_config.RUN_DIR, sim_config.CONFIG_FILENAME)

	save_json(config_path, sim_config._CONFIG)

	logger.debug(f"Config saved in {config_path}")


def append_to_summary(simulation_run: SimulationRun) -> None:
	summary_row = {
		"lags_p": sim_config.LAGS_P,
		"buffer_k": sim_config.BUFFER_SIZE_K,
		"threshold_d": sim_config.THRESHOLD_D,
		"seed": sim_config.SEED,
		"learning_rate": sim_config.LEARNING_RATE,
		"eta0": sim_config.ETA0,
		"clustering_k": simulation_run.metrics.get("selected_k", np.nan),
		"ARI": simulation_run.metrics.get("ari", np.nan),
		"n_cloud": simulation_run.cloud_data.cloud.shape[0],
		"simulation_duration": simulation_run.sim_stats.get("simulation_duration", np.nan),
		"num_divergence_checks": simulation_run.sim_stats.get("num_divergence_checks", np.nan),
		"num_divergences": simulation_run.sim_stats.get("num_divergences", np.nan),
	}

	summary_path = append_to_summary_csv(summary_row)
	logger.debug(f"Appended results to {summary_path}")
