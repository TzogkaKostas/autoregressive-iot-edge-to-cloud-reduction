from pathlib import Path
import sys


if __name__ == "__main__":
	repo_root = Path(__file__).resolve().parent
	src_root = repo_root / "src"
	sys.path.insert(0, str(src_root))

	from simulation.main import main

	main()
