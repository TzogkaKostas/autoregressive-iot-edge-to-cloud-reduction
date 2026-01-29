import argparse
import json
from pathlib import Path
from typing import Any

CONFIG_PATH_DEFAULT = "config/config.json"
_CONFIG: dict[str, Any] = {}


def load_config_file(path: str | Path) -> dict[str, Any]:
	config = json.loads(Path(path).read_text(encoding="utf-8"))
	global _CONFIG
	_CONFIG = config
	for key, value in config.items():
		globals()[key] = value
	return config


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()

	parser.add_argument(
		"--config",
		default=CONFIG_PATH_DEFAULT,
		help=f"Path to config.json (default: {CONFIG_PATH_DEFAULT}).",
	)
	parser.add_argument(
		"--dataset",
		help="Override dataset path (default: DATASET in config.json).",
	)
	parser.add_argument(
		"--fast",
		action="store_true",
		help="Use DATASET_CROPPED from config.json.",
	)
	parser.add_argument(
		"-p",
		"--lags_p",
		dest="p",
		type=int,
		help="Override LAGS_P (model lags).",
	)
	parser.add_argument(
		"-k",
		"--buffer_size_k",
		dest="k",
		type=int,
		help="Override BUFFER_SIZE_K (buffer size).",
	)
	parser.add_argument(
		"-d",
		"--threshold_d",
		dest="d",
		type=float,
		help="Override THRESHOLD_D (divergence threshold).",
	)
	parser.add_argument(
		"--seed",
		type=int,
		help="Override SEED for reproducibility.",
	)

	parser.add_argument(
		"--debug",
		action=argparse.BooleanOptionalAction,
		default=None,
		help="Override DEBUG.",
	)

	return parser.parse_args()
