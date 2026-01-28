from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler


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
	cloud: list[np.ndarray] | np.ndarray
	cloud_indices: list[int]
	columns: Optional[list[str]] = None
	timestamps: Optional[np.ndarray] = None

	def finalize(self) -> None:
		if isinstance(self.cloud, list):
			self.cloud = np.array(self.cloud)


@dataclass
class SimulationRun:
	args: Any
	stream: np.ndarray
	cloud_data: CloudData
	sim_stats: Dict[str, Any]
	model_hparams: Dict[str, Any]
	x_scaler: StandardScaler
	y_scaler: StandardScaler
	metrics: Optional[Dict[str, Any]] = None
	viz_info: Optional[Dict[str, Any]] = None
	config: Optional[Dict[str, Any]] = None
