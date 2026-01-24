from typing import List, Tuple

import numpy as np
import pandas as pd


def load_dataset(path: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
    df = pd.read_csv(path, parse_dates=[" TIMESTAMP"])

    timestamps = df[" TIMESTAMP"].to_numpy()
    df = df.drop(columns=[" TIMESTAMP"])

    columns = list(df.columns)
    return df.to_numpy(), columns, timestamps
