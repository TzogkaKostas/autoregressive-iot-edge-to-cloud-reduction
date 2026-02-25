import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import config as sim_config

class DataCol(StrEnum):
	DISPANCESLR = "DISPANCESLR"
	INCLINOMETERYMAX = "INCLINOMETERYMAX"
	INCLINOMETERYZC = "INCLINOMETERYZC"
	GROUNDSPEED = "GROUNDSPEED"
	DEPTH = "DEPTH"
	INCLINOMETERXZC = "INCLINOMETERXZC"
	MEPOWER = "MEPOWER"
	METORQUE = "METORQUE"
	INCLINOMETERXMAX = "INCLINOMETERXMAX"
	TRANSVERSEGROUNDSPEED = "TRANSVERSEGROUNDSPEED"
	WINDANGLE = "WINDANGLE"
	WINDSPEED = "WINDSPEED"
	MEFOFLOW = "MEFOFLOW"
	DEPTHOFFSET = "DEPTHOFFSET"
	INCLINOMETERYMIN = "INCLINOMETERYMIN"
	COMMANDEDRUDDERANGLE = "COMMANDEDRUDDERANGLE"
	VESSELHEAD = "VESSELHEAD"
	LATITUDE = "LATITUDE"
	MERPM = "MERPM"
	RUDDERANGLE = "RUDDERANGLE"
	SPEEDKNOTS = "SPEEDKNOTS"
	LONGTITUDE = "LONGTITUDE"
	INCLINOMETERXMIN = "INCLINOMETERXMIN"
	GEFOTOTALVOLUME = "GEFOTOTALVOLUME"
	GEFOFLOW = "GEFOFLOW"
	WATERSPEED = "WATERSPEED"
	TRACKDEGREES = "TRACKDEGREES"
	MEFOTOTALVOLUME = "MEFOTOTALVOLUME"
	TOTALACCUMULATEDDISTANCE = "TOTALACCUMULATEDDISTANCE"
	TIMESTAMP = "TIMESTAMP"

	@classmethod
	def get_columns(cls) -> list[str]:
		return [col.value for col in cls if col != cls.TIMESTAMP]


@dataclass
class CloudData:
	cloud: Optional[list[np.ndarray]] | np.ndarray
	cloud_indices: Optional[list[int]]
	columns: Optional[list[str]] = None
	timestamps: Optional[np.ndarray] = None

	def flush_buffer(self, buffer: "Buffer", finalize_cloud: bool = False) -> None:
		for entry in buffer.items:
			self.cloud.append(entry.value)
			self.cloud_indices.append(entry.idx)
		buffer.items.clear()

		if finalize_cloud:
			self.cloud = np.array(self.cloud)


@dataclass
class BufferItem:
	idx: int
	value: np.ndarray


@dataclass(init=False)
class Buffer:
	items: list[BufferItem]

	def __init__(self, stream: np.ndarray) -> None:
		self.items = [
			BufferItem(idx=i, value=stream[i])
			for i in range(sim_config.BUFFER_SIZE_K)
		]

	def __len__(self) -> int:
		return len(self.items)

	def append_item(self, idx: int, value: np.ndarray) -> None:
		self.items.append(BufferItem(idx=idx, value=value))

	def pop_oldest(self) -> BufferItem:
		return self.items.pop(0)

	def update_buffer(self, t: int, target: np.ndarray) -> None:
		if len(self.items) == sim_config.BUFFER_SIZE_K:
			self.pop_oldest()
		self.append_item(t, target)

	def last_n_values(self, lags_p: int) -> list[np.ndarray]:
		return [entry.value for entry in self.items[-lags_p:]]


@dataclass
class Stats:
	num_divergence_checks: int = 0
	num_divergences: int = 0
	error_sum: float = 0.0
	error_max: float = 0.0

	def update_stats(self, error: float, diverged: bool) -> None:
		self.num_divergence_checks += 1
		self.error_sum += error
		if error > self.error_max:
			self.error_max = error
		if diverged:
			self.num_divergences += 1

	def finalize(self, simulation_start: float) -> Dict[str, Any]:
		simulation_duration = round(time.time() - simulation_start, 3)
		error_avg = self.error_sum / self.num_divergence_checks
		return {
			"simulation_duration": simulation_duration,
			"num_divergence_checks": self.num_divergence_checks,
			"num_divergences": self.num_divergences,
			"error_avg": error_avg,
			"error_max": self.error_max,
		}


@dataclass
class SimulationRun:
	stream: np.ndarray
	cloud_data: CloudData
	sim_stats: Dict[str, Any]
	model_hparams: Dict[str, Any]
	x_scaler: StandardScaler
	y_scaler: StandardScaler
	metrics: Optional[Dict[str, Any]] = None
	viz_info: Optional[Dict[str, Any]] = None
