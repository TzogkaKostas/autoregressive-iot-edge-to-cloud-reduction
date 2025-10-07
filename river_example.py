# pip install river==0.19.0 numpy

import numpy as np
from river import linear_model, preprocessing

# --- Simulated 2D time series ---
np.random.seed(42)
T = 100
y1 = np.cumsum(np.random.randn(T))
y2 = 0.5 * y1 + 0.3 * np.roll(y1, 1) + np.random.randn(T) * 0.5

# Combine into stream of dicts
series = [{'y1': a, 'y2': b} for a, b in zip(y1, y2)]

# --- Parameters ---
lags = 3  # number of lag steps to use

# --- Manual lag buffer ---
history = []  # will store previous observations

# Two online models (one per output variable)
model_y1 = preprocessing.StandardScaler() | linear_model.LinearRegression()
model_y2 = preprocessing.StandardScaler() | linear_model.LinearRegression()

# --- Streaming loop ---
for t, obs in enumerate(series):
    # Build lag features manually
    if len(history) >= lags:
        features = {}
        for i in range(1, lags + 1):
            features[f'y1_lag{i}'] = history[-i]['y1']
            features[f'y2_lag{i}'] = history[-i]['y2']

        # Predict current step
        y1_pred = model_y1.predict_one(features)
        y2_pred = model_y2.predict_one(features)

        print(f"t={t:3d} | true y1={obs['y1']:.3f}, pred y1={y1_pred:.3f} | "
              f"true y2={obs['y2']:.3f}, pred y2={y2_pred:.3f}")

        # Update models with true target values
        model_y1.learn_one(features, obs['y1'])
        model_y2.learn_one(features, obs['y2'])

    # Add current obs to history
    history.append(obs)

# --- Predict next step ---
features = {}
for i in range(1, lags + 1):
    features[f'y1_lag{i}'] = history[-i]['y1']
    features[f'y2_lag{i}'] = history[-i]['y2']

next_pred_y1 = model_y1.predict_one(features)
next_pred_y2 = model_y2.predict_one(features)

print("\nNext-step predictions:")
print("y1_next =", next_pred_y1)
print("y2_next =", next_pred_y2)
