from typing import Any, Dict, Protocol, Tuple

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from . import config as sim_config


class Scaler(Protocol):
	def partial_fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Scaler": ...
	def transform(self, X: np.ndarray) -> np.ndarray: ...
	def inverse_transform(self, X: np.ndarray) -> np.ndarray: ...


class IdentityScaler:
	def partial_fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "IdentityScaler":
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		return X

	def inverse_transform(self, X: np.ndarray) -> np.ndarray:
		return X


def create_model() -> MultiOutputRegressor:
	base_model = SGDRegressor(
		learning_rate=sim_config.LEARNING_RATE,
		eta0=sim_config.ETA0,
		power_t=sim_config.POWER_T,
		random_state=sim_config.SEED,
		loss=sim_config.LOSS,
		epsilon=sim_config.EPSILON,
		penalty=sim_config.PENALTY,
		alpha=sim_config.ALPHA,
		l1_ratio=sim_config.L1_RATIO,
		average=sim_config.AVERAGE,
		fit_intercept=sim_config.FIT_INTERCEPT,
	)
	return MultiOutputRegressor(base_model)


def get_model_hyperparams(model: MultiOutputRegressor) -> Dict[str, Any]:
	base = model.estimator
	return base.get_params(deep=True)


def get_initial_data(
	stream: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
	X_init = []
	Y_init = []

	p = sim_config.LAGS_P
	k = sim_config.BUFFER_SIZE_K

	for i in range(p, k):
		X_init.append(stream[i - p : i].flatten())
		Y_init.append(stream[i])

	return np.array(X_init), np.array(Y_init)


def fit_initial_model(
	stream: np.ndarray,
	x_scaler: Scaler,
	y_scaler: Scaler,
) -> MultiOutputRegressor:
	model = create_model()

	X_init, Y_init = get_initial_data(stream)

	x_scaler.partial_fit(X_init)
	y_scaler.partial_fit(Y_init)

	X_init_s = x_scaler.transform(X_init)
	Y_init_s = y_scaler.transform(Y_init)

	model.partial_fit(X_init_s, Y_init_s)
	return model


def init_model(stream: np.ndarray) -> Tuple[MultiOutputRegressor, Scaler, Scaler, Dict[str, Any]]:
	if sim_config.SCALING:
		x_scaler = StandardScaler()
		y_scaler = StandardScaler()
	else:
		x_scaler = IdentityScaler()
		y_scaler = IdentityScaler()
	model = fit_initial_model(stream, x_scaler, y_scaler)
	model_hparams = get_model_hyperparams(model)
	return model, x_scaler, y_scaler, model_hparams
