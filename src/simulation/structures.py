from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class CloudData:
	cloud: List[np.ndarray] | np.ndarray
	cloud_indices: List[int]
	columns: Optional[List[str]] = None
	timestamps: Optional[np.ndarray] = None

	def finalize(self) -> None:
		if isinstance(self.cloud, list):
			self.cloud = np.array(self.cloud)
