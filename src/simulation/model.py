from typing import Any, Dict, Tuple

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from .config import SEED


def create_model() -> MultiOutputRegressor:
	base_model = SGDRegressor(
		learning_rate="invscaling",
		eta0=1e-3,
		power_t=0.5,
		random_state=SEED,
	)
	return MultiOutputRegressor(base_model)


def get_model_hyperparams(model: MultiOutputRegressor) -> Dict[str, Any]:
	# MultiOutputRegressor stores a base estimator (unfitted clone)
	base = model.estimator
	try:
		return base.get_params(deep=True)
	except Exception:
		return {}


def get_initial_data(
	stream: np.ndarray,
	p: int,
	k: int,
) -> Tuple[np.ndarray, np.ndarray]:
	X_init = []
	Y_init = []

	for i in range(0, k):
		X_init.append(stream[i : i + p].flatten())
		Y_init.append(stream[i + p])

	return np.array(X_init), np.array(Y_init)


def initialization(
	stream: np.ndarray,
	p: int,
	buffer_size_k: int,
	x_scaler: StandardScaler,
	y_scaler: StandardScaler,
) -> MultiOutputRegressor:
	model = create_model()
	initial_k = min(buffer_size_k, max(1, len(stream) - p))
	X_init, Y_init = get_initial_data(stream, p, initial_k)

	x_scaler.partial_fit(X_init)
	y_scaler.partial_fit(Y_init)

	X_init_s = x_scaler.transform(X_init)
	Y_init_s = y_scaler.transform(Y_init)

	model.partial_fit(X_init_s, Y_init_s)
	return model


def init_model(
	stream: np.ndarray,
	p: int,
	k: int,
) -> Tuple[MultiOutputRegressor, StandardScaler, StandardScaler, Dict[str, Any]]:
	x_scaler = StandardScaler()
	y_scaler = StandardScaler()
	model = initialization(stream, p, k, x_scaler, y_scaler)
	model_hparams = get_model_hyperparams(model)
	return model, x_scaler, y_scaler, model_hparams


def scaler_stats(scaler: StandardScaler, name: str, first_n: int = 10) -> Dict[str, Any]:
	# Avoid dumping huge arrays; keep shapes + first few values
	stats: Dict[str, Any] = {"name": name}
	stats["n_features_in_"] = int(getattr(scaler, "n_features_in_", -1)) if hasattr(scaler, "n_features_in_") else None
	stats["n_samples_seen_"] = int(getattr(scaler, "n_samples_seen_", 0)) if hasattr(scaler, "n_samples_seen_") else None

	if hasattr(scaler, "mean_"):
		stats["mean_head"] = np.asarray(scaler.mean_[:first_n]).tolist()
	else:
		stats["mean_head"] = None

	if hasattr(scaler, "var_"):
		stats["var_head"] = np.asarray(scaler.var_[:first_n]).tolist()
	else:
		stats["var_head"] = None

	return stats
