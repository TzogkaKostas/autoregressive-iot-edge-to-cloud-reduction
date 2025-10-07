import numpy as np
from sklearn.linear_model import SGDRegressor
import pandas as pd

# Example time series
# y = np.array([10, 11, 12, 13, 12, 14, 15, 16, 15, 17], dtype=float)

# df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min_cropped.csv', index_col=-1)
df = pd.read_csv('DATASET_CMA_CGM_NERVAL_5min.csv', index_col=-1)
print(df) 
print(df.columns)


y = np.array(df.values.tolist())

# Choose autoregression order (number of lags)
p = 3  

# Build lagged dataset
X, Y = [], []
for t in range(p, len(y)):
    X.append(y[t-p:t])   # last p values
    Y.append(y[t])       # current value
X, Y = np.array(X), np.array(Y)

# print("Features (lags):\n", X)
# print("Targets:\n", Y)

print("Features (lags):\n", X[0])
print("Targets:\n", Y[0])

# Train SGDRegressor
model = SGDRegressor(max_iter=1000, tol=1e-3, random_state=42)
model.fit(X, Y)

print("\nLearned coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# Forecast the next value after the series
last_lags = y[-p:]              # last p values
next_pred = model.predict([last_lags])

print("\nLast lags:", last_lags)
print("Next predicted value:", next_pred[0])
