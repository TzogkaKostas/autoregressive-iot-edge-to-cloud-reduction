from typing import List

import numpy as np
import pandas as pd


def save_cloud_to_path(
    cloud: np.ndarray,
    columns: List[str],
    timestamps: np.ndarray,
    cloud_indices: List[int],
    out_path: str,
) -> None:
    df = pd.DataFrame(cloud, columns=columns)
    df["TIMESTAMP"] = timestamps[cloud_indices]
    df.to_csv(out_path, index=False)
