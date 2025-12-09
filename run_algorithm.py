import argparse
import random
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import SGDRegressor
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.multioutput import MultiOutputRegressor


def get_initial_data(original_stream: np.ndarray, p: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare the initial rolling window data for the SGD regressor."""
    X_init = []
    Y_init = []

    for i in range(0, k):
        X_init.append(original_stream[i : i + p].flatten())
        Y_init.append(original_stream[i + p])

    return np.array(X_init), np.array(Y_init)


def random_draw(i: int, k: int) -> bool:
    """Algorithm R draw to decide whether to update the buffer."""
    j = random.randint(0, i)
    return j <= k


def compare_divergence_TEST(current_item: np.ndarray, predicted_item: np.ndarray, threshold: float) -> Tuple[bool, float]:
    """Testing-only divergence helper comparing x_t to predicted buffer-based value."""
    rmse = float(np.sqrt(np.mean((current_item - predicted_item) ** 2)))
    return rmse > threshold, rmse


def compare_divergence(
    model: MultiOutputRegressor,
    buffer: list,
    p: int,
    current_item: np.ndarray,
    fallback_pred: np.ndarray,
    threshold: float,
) -> Tuple[bool, float, np.ndarray]:
    """Check divergence using RMSE between current item and predicted item built from the buffer."""
    # Testing hook; comment out the next line to use the real implementation below.
    return (*compare_divergence_TEST(current_item, fallback_pred, threshold), fallback_pred)

    if len(buffer) >= p:
        buffer_window = np.array(buffer[-p:]).flatten().reshape(1, -1)
        predicted_item = model.predict(buffer_window)
    else:
        predicted_item = fallback_pred

    rmse = float(np.sqrt(np.mean((current_item - predicted_item) ** 2)))
    return rmse > threshold, rmse, predicted_item


def parse_args():
    parser = argparse.ArgumentParser(description="Run online multi-output SGD regression simulation.")
    parser.add_argument(
        "--dataset",
        default="DATASET_CMA_CGM_NERVAL_5min_cropped.csv",
        help="Path to the CSV dataset (default: DATASET_CMA_CGM_NERVAL_5min_cropped.csv)",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=3,
        help="Window length p for the SGD regressor (default: 3)",
    )
    parser.add_argument(
        "--sgd-buffer",
        type=int,
        default=5,
        help="Initial buffer size k for the SGD regressor (default: 5)",
    )
    parser.add_argument(
        "--div-threshold",
        type=float,
        default=0.1,
        help="RMSE threshold for marking a point as divergent (default: 0.1)",
    )
    return parser.parse_args()


def run_simulation(
    original_stream: np.ndarray,
    p: int,
    buffer_size_k: int,
    divergence_threshold: float,
):
    base_model = SGDRegressor(
        learning_rate="constant",
        eta0=0.001,
        tol=None,
        random_state=42,
    )
    model = MultiOutputRegressor(base_model)

    # Seed the model with the initial windowed data.
    initial_k = min(buffer_size_k, max(1, len(original_stream) - p))
    X_init, Y_init = get_initial_data(original_stream, p, initial_k)
    model.partial_fit(X_init, Y_init)

    buffer = list(original_stream[:buffer_size_k])
    cloud = []
    divergence_count = 0

    for t in range(p + buffer_size_k, len(original_stream)):
        window_t = original_stream[t - p : t].flatten().reshape(1, -1)
        x_t = original_stream[t].reshape(1, -1)

        y_pred_stream = model.predict(window_t)
        model.partial_fit(window_t, x_t)

        i = t - (p + buffer_size_k)  # index within the streaming loop
        if not random_draw(i, buffer_size_k):
            continue

        if len(buffer) == buffer_size_k:
            buffer.pop(0)
        buffer.append(original_stream[t])

        diverged, rmse_scalar, prediction = compare_divergence(
            model=model,
            buffer=buffer,
            p=p,
            current_item=x_t,
            fallback_pred=y_pred_stream,
            threshold=divergence_threshold,
        )

        rmse_per_var = np.sqrt(np.mean((x_t - prediction) ** 2, axis=0))

        print(f"t={t} -> pred: {prediction[0][:4]}")
        print(f"t={t} -> true: {x_t[0][:4]}")
        if diverged:
            divergence_count += 1
            print(f"t={t} -> divergence detected; RMSE={rmse_scalar:.6f}")
        print(f"t={t} -> RMSE: {np.round(rmse_per_var[:4], 6)}\n")

        if diverged:
            cloud.extend(buffer)
            buffer = []

    x_n = original_stream[-p:].flatten().reshape(1, -1)
    y_n = model.predict(x_n)

    print(f"xn-p, ..., xn: {x_n}")
    print(f"predicted xn+1: {y_n[0][:4]}")
    print(f"Divergences detected: {divergence_count}")

    return original_stream, cloud


def run_evalution(original_stream: np.ndarray, cloud) -> None:
    """Evaluation mirroring simulation.py."""
    cloud_array = np.array(cloud) if cloud else np.empty((0, original_stream.shape[1]))
    combined_vectors = np.vstack([original_stream, cloud_array]) if len(cloud_array) else original_stream
    labels_true = [0] * len(original_stream) + [1] * len(cloud)

    if len(combined_vectors) and len(labels_true) == len(combined_vectors):
        features = combined_vectors[:, :-1]
        kmeans = KMeans(n_clusters=2, n_init="auto", random_state=42)
        labels_pred = kmeans.fit_predict(features)
        ari = adjusted_rand_score(labels_true, labels_pred)
        print(f"Cloud size: {len(cloud)}")
        print(f"ARI: {ari}")
    else:
        print("Skipping evaluation: no cloud points collected.")


def main():
    args = parse_args()
    df = pd.read_csv(args.dataset, index_col=-1)
    original_stream_np = df.to_numpy()
    print(f"Loaded dataset {args.dataset} with shape {df.shape}")

    original_stream, cloud = run_simulation(
        original_stream=original_stream_np,
        p=args.p,
        buffer_size_k=args.sgd_buffer,
        divergence_threshold=args.div_threshold,
    )
    run_evalution(original_stream, cloud)


if __name__ == "__main__":
    main()
