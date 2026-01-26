from typing import List, Tuple

import numpy as np
import pandas as pd


def load_dataset(path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
	df = pd.read_csv(path, parse_dates=[" TIMESTAMP"])

	timestamps = df[" TIMESTAMP"].to_numpy()
	df = df.drop(columns=[" TIMESTAMP"])

	columns = list(df.columns)
	return df.to_numpy(), columns, timestamps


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
