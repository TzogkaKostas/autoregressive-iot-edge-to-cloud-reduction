import os
import subprocess
import sys
import time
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
    get_package_versions,
    make_simulation_dir,
    save_json,
    set_global_seed,
    setup_logging,
)
from .model import get_model_hyperparams, initialization, scaler_stats
from .saving import save_cloud_to_path
from .simulation import run_simulation


def setup_run(args) -> Tuple[str, Any, float]:
    run_dir = make_simulation_dir(SIMULATIONS_ROOT_DEFAULT, args.p, args.k, args.d, args.seed)
    logger = setup_logging(run_dir)
    total_start = time.time()

    logger.info("Dataset: %s | p: %d | d: %s | k: %d | seed: %d", args.dataset, args.p, args.d, args.k, args.seed)
    logger.info("Simulation directory: %s", run_dir)
    return run_dir, logger, total_start


def load_stream(args, logger) -> Tuple[np.ndarray, List[str], np.ndarray]:
    original_stream, columns, timestamps = load_dataset(args.dataset)
    logger.info("Loaded stream shape: %s", original_stream.shape)
    return original_stream, columns, timestamps


def init_model(args, original_stream: np.ndarray) -> Tuple[Any, StandardScaler, StandardScaler, Dict[str, Any]]:
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    model = initialization(original_stream, args.p, args.k, x_scaler, y_scaler, args.seed)
    model_hparams = get_model_hyperparams(model)
    return model, x_scaler, y_scaler, model_hparams


def run_simulation_and_log(
    args,
    original_stream: np.ndarray,
    model,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    logger,
) -> Tuple[np.ndarray, List[int], float, Dict[str, Any]]:
    cloud, cloud_indices, sim_duration_sec, sim_stats = run_simulation(
        original_stream=original_stream,
        p=args.p,
        buffer_size_k=args.k,
        divergence_threshold=args.d,
        model=model,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        debug_dims=DEBUG_DIMS_DEFAULT,
        logger=logger,
    )

    logger.info("SIMULATION duration: %.3f sec", sim_duration_sec)
    logger.info("Cloud stored: %d points", cloud.shape[0])
    logger.info("num_divergences: %d", sim_stats["num_divergences"])
    logger.info("avg_rmse_pred_diff_scaled: %s", sim_stats["avg_rmse_pred_diff_scaled"])
    logger.info("max_rmse_pred_diff_scaled: %s", sim_stats["max_rmse_pred_diff_scaled"])
    return cloud, cloud_indices, sim_duration_sec, sim_stats


def save_cloud(
    run_dir: str,
    cloud: np.ndarray,
    columns: List[str],
    timestamps: np.ndarray,
    cloud_indices: List[int],
    logger,
) -> str:
    cloud_path = os.path.join(run_dir, "cloud.csv")
    save_cloud_to_path(cloud, columns, timestamps, cloud_indices, cloud_path)
    logger.info("Saved cloud.csv: %s", cloud_path)
    return cloud_path


def evaluate_cloud(args, original_stream: np.ndarray, cloud: np.ndarray, logger) -> Dict[str, Any]:
    return run_evaluation_option1_return_metrics(
        original_stream=original_stream,
        cloud=cloud,
        k_min=EVAL_K_MIN_DEFAULT,
        k_max=EVAL_K_MAX_DEFAULT,
        seed=args.seed,
        logger=logger,
    )


def run_visualization(args, run_dir: str, cloud_path: str, logger) -> Dict[str, Any]:
    viz_out_dir = os.path.join(run_dir, VIZ_DIRNAME, VIZ_SUBDIR_CLUSTERING)
    logger.info("Running data_analysis.clustering for visualization...")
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
    )

    return {
        "tool": "data_analysis.clustering",
        "out_dir": viz_out_dir,
        "k": int(VIZ_K_DEFAULT),
        "seed": int(args.seed),
    }


def finalize_metrics(
    metrics: Dict[str, Any],
    run_dir: str,
    cloud_path: str,
    sim_duration_sec: float,
    total_runtime_sec: float,
    sim_stats: Dict[str, Any],
    model_hparams: Dict[str, Any],
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    viz_info: Dict[str, Any],
) -> Dict[str, Any]:
    metrics = dict(metrics)
    metrics["simulation_duration_sec"] = float(sim_duration_sec)
    metrics["total_runtime_sec"] = float(total_runtime_sec)
    metrics["run_dir"] = run_dir
    metrics["cloud_csv"] = cloud_path
    metrics["sim_stats"] = sim_stats
    metrics["model_hyperparams"] = model_hparams
    metrics["x_scaler_stats"] = scaler_stats(x_scaler, "x_scaler", first_n=10)
    metrics["y_scaler_stats"] = scaler_stats(y_scaler, "y_scaler", first_n=10)
    metrics["viz"] = viz_info
    return metrics


def save_metrics(run_dir: str, metrics: Dict[str, Any], logger) -> None:
    metrics_path = os.path.join(run_dir, "metrics.json")
    save_json(metrics_path, metrics)
    logger.info("Saved metrics.json: %s", metrics_path)


def build_config(args, run_dir: str) -> Dict[str, Any]:
    config = vars(args).copy()
    config["run_dir"] = run_dir
    config["git"] = get_git_info()
    config["package_versions"] = get_package_versions()
    config["command_line"] = " ".join([sys.executable] + sys.argv)
    return config


def save_config(run_dir: str, config: Dict[str, Any], logger) -> None:
    config_path = os.path.join(run_dir, "config.json")
    save_json(config_path, config)
    logger.info("Saved config.json: %s", config_path)


def append_summary(args, run_dir: str, metrics: Dict[str, Any], sim_stats: Dict[str, Any], config: Dict[str, Any], logger) -> None:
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
        "git_is_dirty": config["git"].get("git_is_dirty", None),
    }
    append_summary_csv(SIMULATIONS_ROOT_DEFAULT, summary_row)
    logger.info("Appended to summary.csv: %s", os.path.join(SIMULATIONS_ROOT_DEFAULT, "summary.csv"))


def log_total_runtime(total_start: float, logger) -> float:
    total_runtime_sec = float(round(time.time() - total_start, 3))
    logger.info("TOTAL runtime: %.3f sec", total_runtime_sec)
    return total_runtime_sec


def run_simulation_job(args) -> None:
    run_dir, logger, total_start = setup_run(args)
    original_stream, columns, timestamps = load_stream(args, logger)
    model, x_scaler, y_scaler, model_hparams = init_model(args, original_stream)

    cloud, cloud_indices, sim_duration_sec, sim_stats = run_simulation_and_log(
        args,
        original_stream,
        model,
        x_scaler,
        y_scaler,
        logger,
    )

    cloud_path = save_cloud(run_dir, cloud, columns, timestamps, cloud_indices, logger)
    metrics = evaluate_cloud(args, original_stream, cloud, logger)
    viz_info = run_visualization(args, run_dir, cloud_path, logger)
    total_runtime_sec = log_total_runtime(total_start, logger)

    metrics = finalize_metrics(
        metrics=metrics,
        run_dir=run_dir,
        cloud_path=cloud_path,
        sim_duration_sec=sim_duration_sec,
        total_runtime_sec=total_runtime_sec,
        sim_stats=sim_stats,
        model_hparams=model_hparams,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        viz_info=viz_info,
    )
    save_metrics(run_dir, metrics, logger)

    config = build_config(args, run_dir)
    save_config(run_dir, config, logger)

    append_summary(args, run_dir, metrics, sim_stats, config, logger)
    logger.info("DONE. Simulation saved in: %s", run_dir)


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    run_simulation_job(args)


if __name__ == "__main__":
    main()
