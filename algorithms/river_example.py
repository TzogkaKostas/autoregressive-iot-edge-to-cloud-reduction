import numpy as np
import pandas as pd
from river import linear_model, preprocessing, metrics
from river import optim

# --- Load dataset ---
# df = pd.read_csv("DATASET_CMA_CGM_NERVAL_5min.csv", index_col=-1)
df = pd.read_csv("DATASET_CMA_CGM_NERVAL_5min_cropped.csv", index_col=-1)
Y = df.to_numpy()
T, n_vars = Y.shape
p = 3  # number of lags

print(f"Loaded dataset with {T} time steps and {n_vars} variables (p={p}).")

# --- Initialize models and RMSE metric ---
# forget_factor = 0.995  # used only in scaler now
# models = {
    # f"y{i}": preprocessing.StandardScaler()#forget_factor=forget_factor)
            #  | linear_model.LinearRegression()
    # for i in range(n_vars)
# }
optimizer = optim.SGD(0.00001)  # much smaller than default 0.01
models = {f"y{i}": linear_model.LinearRegression(optimizer=optimizer) for i in range(n_vars)}

metric = metrics.RMSE()

history = []

# --- Online training + live monitoring ---
for t in range(T):
    history.append(Y[t])

    if len(history) <= p:
        continue

    # --- Build lag features ---
    features = {}
    for var in range(n_vars):
        for lag in range(1, p + 1):
            features[f"y{var}_lag{lag}"] = history[-lag-1][var]

    print(features)
    exit()

    target = history[-1]

    # --- Predict before learning ---
    preds = np.array([models[f"y{i}"].predict_one(features) or 0.0 for i in range(n_vars)])

    # --- Update RMSE ---
    for i in range(n_vars):
        metric.update(target[i], preds[i])

    num_of_vars = 5
    # --- Print sample outputs ---
    if t % 100 == 0 or t < 20:
        diffs = target[:num_of_vars] - preds[:num_of_vars]
        print(f"t={t:5d} | "
              f"pred={np.round(preds[:num_of_vars], 3)} | "
              f"true={np.round(target[:num_of_vars], 3)} | "
              f"diff={np.round(diffs, 3)} | "
              f"RMSE={metric.get():.5f}")

    # --- Online update (no forgetting mechanism now) ---
    for i in range(n_vars):
        models[f"y{i}"].learn_one(features, target[i])

        # # Optional forgetting (disabled)
        # models[f"y{i}"].weights = {
        #     k: v * forget_factor for k, v in models[f"y{i}"].weights.items()
        # }

# --- Final RMSE ---
print(f"\n✅ Final RMSE across all variables: {metric.get():.6f}")

# --- Forecast next unseen vector ---
last_features = {}
for var in range(n_vars):
    for lag in range(1, p + 1):
        last_features[f"y{var}_lag{lag}"] = history[-lag][var]

next_pred = np.array([models[f"y{i}"].predict_one(last_features) for i in range(n_vars)])
print("\nPredicted next vector (first 10 vars):")
print(np.round(next_pred[:10], 4))
