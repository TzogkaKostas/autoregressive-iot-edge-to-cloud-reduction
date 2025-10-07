import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# make a trending series
n = 100
trend = np.arange(n) * 0.5      # upward trend
noise = np.random.normal(0, 1, n)
y = trend + noise

s = pd.Series(y)

plt.figure(figsize=(10,4))
plt.plot(s)
plt.title("Non-stationary series (trend)")
plt.show()


s_diff = s.diff().dropna()

print("kostas")

plt.figure(figsize=(10,4))
plt.plot(s_diff)
plt.title("Differenced series (stationary)")
plt.show()
