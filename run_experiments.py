import json
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import OmegaConf

CONFIG_PATH = Path("config/config.json")
TMP_CONFIG_PATH = Path("config/tmp_config.json")


@hydra.main(config_path="config", config_name="sweep", version_base=None)
def main(cfg) -> int:
	base_config = json.loads(CONFIG_PATH.read_text())

	cfg_dict = OmegaConf.to_container(cfg, resolve=True)
	cfg_dict.pop("hydra", None)
	overrides = {k: v for k, v in cfg_dict.items() if v is not None}

	TMP_CONFIG_PATH.write_text(json.dumps({**base_config, **overrides}, indent=2))
	return subprocess.run(
		[sys.executable, "run_simulation.py", "--config", str(TMP_CONFIG_PATH)],
		check=False,
	).returncode


if __name__ == "__main__":
	raise SystemExit(main())
