import logging
import os

from . import config as sim_config

LOGGER_NAME = "run_simulation"
logger = logging.getLogger(LOGGER_NAME)


def setup_logging(run_dir: str, debug: bool = False) -> logging.Logger:
	level = logging.DEBUG if debug else logging.INFO
	logger.setLevel(level)

	log_path = os.path.join(run_dir, sim_config.RUN_LOG_FILENAME)

	fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s")

	file_handler  = logging.FileHandler(log_path, mode="w", encoding="utf-8")
	file_handler .setFormatter(fmt)
	file_handler .setLevel(level)

	console_handler  = logging.StreamHandler()
	console_handler .setFormatter(fmt)
	console_handler .setLevel(level)

	logger.addHandler(console_handler )
	logger.addHandler(file_handler )

	logger.info(f"Logging to: {log_path}")
	return logger
