import json
import logging
import os
import subprocess
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

from .config import VIZ_DIRNAME, VIZ_SUBDIR_CLUSTERING

LOGGER_NAME = "run_simulation"
logger = logging.getLogger(LOGGER_NAME)


def set_global_seed(seed: int) -> None:
	import random
	import numpy as np

	random.seed(seed)
	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)


def make_simulation_dir(sim_root: str, p: int, k: int, d: float, seed: int) -> str:
	os.makedirs(sim_root, exist_ok=True)

	ts = datetime.now().strftime("%Y_%m_%d_%H%M%S")
	base_tag = f"p{p}_k{k}_d{d}_seed{seed}"
	run_name = f"{ts}_{base_tag}"

	run_dir = os.path.join(sim_root, run_name)
	os.makedirs(run_dir, exist_ok=True)

	os.makedirs(os.path.join(run_dir, VIZ_DIRNAME), exist_ok=True)
	os.makedirs(os.path.join(run_dir, VIZ_DIRNAME, VIZ_SUBDIR_CLUSTERING), exist_ok=True)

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

	logger.info("Logging to: %s", log_path)
	return logger


def save_json(path: str, obj: Dict[str, Any], sort_keys: bool = True) -> None:
	with open(path, "w", encoding="utf-8") as f:
		json.dump(obj, f, indent=2, sort_keys=sort_keys, default=str)


def append_summary_csv(exp_root: str, row: Dict[str, Any]) -> None:
	summary_path = os.path.join(exp_root, "summary.csv")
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
