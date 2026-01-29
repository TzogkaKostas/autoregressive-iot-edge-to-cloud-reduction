import argparse
import json
from pathlib import Path
from typing import Optional

CONFIG_PATH = Path("config.json")

with CONFIG_PATH.open("r", encoding="utf-8") as f:
	_CONFIG = json.load(f)

for key, value in _CONFIG.items():
	globals()[key] = value


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()

	parser.add_argument(
		"--config",
		default=str(CONFIG_PATH),
		help="Path to config.json.",
	)
	parser.add_argument(
		"--dataset",
		default=DATASET,
	)
	parser.add_argument(
		"--fast",
		action="store_true",
		help="Use the cropped dataset for faster runs.",
	)

	parser.add_argument(
		"-p",
		"--lags_p",
		dest="p",
		type=int,
		default=P_DEFAULT,
	)

	parser.add_argument(
		"-k",
		"--buffer_size_k",
		dest="k",
		type=int,
		default=K_DEFAULT,
	)

	parser.add_argument(
		"-d",
		"--threshold_d",
		dest="d",
		type=float,
		default=D_DEFAULT,
	)

	parser.add_argument(
		"--debug",
		action="store_true",
		help="Enable debug logging.",
	)

	args = parser.parse_args()
	if args.fast:
		args.dataset = DATASET_CROPPED
	return args


def enable_reproducibility(seed: Optional[int] = None) -> None:
	import os
	import random
	import numpy as np

	if seed is None:
		seed = SEED
	random.seed(seed)
	np.random.seed(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)
