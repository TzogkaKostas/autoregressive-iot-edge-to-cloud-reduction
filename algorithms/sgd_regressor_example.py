import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor


def get_initial_data(original_stream, p, k):
    X_init = []
    Y_init = []

    for i in range(0, k):
        X_init.append(original_stream[i : i + p].flatten())
        Y_init.append(original_stream[i + p])

    return np.array(X_init), np.array(Y_init)

DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv"
df = pd.read_csv(
	DATA_PATH,
	index_col=-1,
	parse_dates=[-1]
)
df.columns = df.columns.str.strip()

original_stream = df.to_numpy()
p = 3
buffer_size_K = 5


base_model = SGDRegressor(
    learning_rate='constant',
    eta0=0.001,           # learning rate
    tol=None,             # disable early stopping
    random_state=42
)
model = MultiOutputRegressor(base_model)

X_init, Y_init = get_initial_data(original_stream, p, buffer_size_K)

print(X_init)
print(Y_init)
print(X_init.shape)
print(Y_init.shape)
print(len(X_init))
print(len(Y_init))
exit()

model.partial_fit(X_init, Y_init)

# original_stream = X0, X1, X2, ..., Xn
for t in range(p + buffer_size_K, len(original_stream)):
    # x_t -> Xt-1, Xt-2, ..., Xt-p
    x_t = original_stream[t-p:t].flatten().reshape(1, -1)
    # y_t -> Xt
    y_t = original_stream[t].reshape(1, -1)

    # print("1")
    # print(original_stream[t-p:t])
    # print("2")
    # print(original_stream[t-p:t].flatten())
    # print("3")
    # print(original_stream[t-p:t].flatten().reshape(1, -1))
    # exit()

    y_pred = model.predict(x_t)


    print(f"t={t} -> pred: {y_pred[0][:4]}")
    print(f"t={t} -> true: {y_t[0][:4]}")

    rmse_per_var = np.sqrt(np.mean((y_t - y_pred)**2, axis=0))
    print(f"t={t} -> RMSE: {np.round(rmse_per_var[:4], 6)}\n")

    model.partial_fit(x_t, y_t)

x_n = original_stream[-p:].flatten().reshape(1, -1)
y_n = model.predict(x_n)

print("xn-p, ..., xn: ", x_n)
print("predicted xn+1:", y_n[0][:4])
