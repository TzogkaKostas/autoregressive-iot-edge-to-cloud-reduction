import os
from typing import Any, Dict, List

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

from simulation.config import (
    N_INIT,
    VIZ_CLOUD_MARKER,
    VIZ_COLORS,
    VIZ_MAX_POINTS_STREAM,
    VIZ_REDUCTION_METHOD,
    VIZ_STREAM_MARKER,
    VIZ_STYLE,
)


def viz_get_colors(k: int) -> List[str]:
    if k <= len(VIZ_COLORS):
        return VIZ_COLORS[:k]
    return [VIZ_COLORS[i % len(VIZ_COLORS)] for i in range(k)]


def viz_build_reducer(method: str, n_components: int, seed: int):
    m = (method or "PCA").strip().upper()
    if m == "PCA":
        return PCA(n_components=n_components, random_state=seed)
    if m in ("SVD", "TRUNCATEDSVD"):
        return TruncatedSVD(n_components=n_components, random_state=seed)
    raise ValueError(f"Unknown reduction method: {method}. Supported: PCA, SVD.")


def viz_plot_name(method: str, dims: int, k: int, scaling: bool, prefix: str) -> str:
    m = (method or "PCA").strip().lower()
    d = "2d" if dims == 2 else "3d"
    scale = "scaling" if scaling else "no_scaling"
    return f"{prefix}_{m}_{d}_{k}k_{scale}.png"


def visualize_clustering_py_style(
    original_stream: np.ndarray,
    cloud: np.ndarray,
    out_dir_stream: str,
    out_dir_stream_vs_cloud: str,
    k: int,
    dims: int,
    seed: int,
    use_scaling: bool,
    mode: str,
) -> Dict[str, Any]:
    os.makedirs(out_dir_stream, exist_ok=True)
    os.makedirs(out_dir_stream_vs_cloud, exist_ok=True)

    plt.style.use(VIZ_STYLE)
    colors = viz_get_colors(k)

    # Scaling (fit on full stream)
    if use_scaling:
        scaler = StandardScaler()
        scaler.fit(original_stream)
        Xs = scaler.transform(original_stream)
        Xc = scaler.transform(cloud)
    else:
        Xs = original_stream
        Xc = cloud

    # Subsample stream for plotting clarity
    rng = np.random.RandomState(seed)
    if Xs.shape[0] > VIZ_MAX_POINTS_STREAM:
        idx = rng.choice(Xs.shape[0], size=VIZ_MAX_POINTS_STREAM, replace=False)
        Xs_plot = Xs[idx]
    else:
        Xs_plot = Xs

    km = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed)
    labels_stream_plot = km.fit_predict(Xs_plot)
    labels_cloud = km.predict(Xc)

    reducer = viz_build_reducer(VIZ_REDUCTION_METHOD, dims, seed)
    Zs = reducer.fit_transform(Xs_plot)
    Zc = reducer.transform(Xc)

    out: Dict[str, Any] = {}

    # stream-only
    if mode in ("stream", "both"):
        fname = viz_plot_name(VIZ_REDUCTION_METHOD, dims, k, use_scaling, prefix="stream")
        fpath = os.path.join(out_dir_stream, fname)

        if dims == 2:
            fig = plt.figure(figsize=(12, 7))
            for cl in range(k):
                mask = labels_stream_plot == cl
                if np.any(mask):
                    plt.scatter(
                        Zs[mask, 0],
                        Zs[mask, 1],
                        c=colors[cl],
                        s=10,
                        alpha=0.70,
                        marker=VIZ_STREAM_MARKER,
                        label=f"Cluster {cl}",
                    )
            plt.title(f"Stream clusters ({VIZ_REDUCTION_METHOD} {dims}D) | K={k}")
            plt.xlabel("Comp 1")
            plt.ylabel("Comp 2")
            plt.grid(True)
            plt.legend(loc="best", fontsize=9, frameon=True)
            plt.tight_layout()
            plt.savefig(fpath, dpi=150)
            plt.close(fig)
        else:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection="3d")
            for cl in range(k):
                mask = labels_stream_plot == cl
                if np.any(mask):
                    ax.scatter(
                        Zs[mask, 0],
                        Zs[mask, 1],
                        Zs[mask, 2],
                        c=colors[cl],
                        s=10,
                        alpha=0.70,
                        marker=VIZ_STREAM_MARKER,
                        label=f"Cluster {cl}",
                    )
            ax.set_title(f"Stream clusters ({VIZ_REDUCTION_METHOD} {dims}D) | K={k}")
            ax.set_xlabel("Comp 1")
            ax.set_ylabel("Comp 2")
            ax.set_zlabel("Comp 3")
            ax.legend(loc="best", fontsize=9, frameon=True)
            plt.tight_layout()
            plt.savefig(fpath, dpi=150)
            plt.close(fig)

        out["stream_plot"] = fpath

    # stream vs cloud
    if mode == "both":
        fname = viz_plot_name(VIZ_REDUCTION_METHOD, dims, k, use_scaling, prefix="stream_vs_cloud")
        fpath = os.path.join(out_dir_stream_vs_cloud, fname)

        if dims == 2:
            fig = plt.figure(figsize=(12, 7))

            for cl in range(k):
                mask = labels_stream_plot == cl
                if np.any(mask):
                    plt.scatter(
                        Zs[mask, 0],
                        Zs[mask, 1],
                        c=colors[cl],
                        s=8,
                        alpha=0.15,
                        marker=VIZ_STREAM_MARKER,
                        label=f"Stream cl {cl}",
                    )

            for cl in range(k):
                mask = labels_cloud == cl
                if np.any(mask):
                    plt.scatter(
                        Zc[mask, 0],
                        Zc[mask, 1],
                        c=colors[cl],
                        s=55,
                        alpha=0.95,
                        marker=VIZ_CLOUD_MARKER,
                        linewidths=1.6,
                        label=f"Cloud cl {cl}",
                    )

            plt.title(f"Stream vs Cloud ({VIZ_REDUCTION_METHOD} {dims}D) | K={k}")
            plt.xlabel("Comp 1")
            plt.ylabel("Comp 2")
            plt.grid(True)

            handles, labels = plt.gca().get_legend_handles_labels()
            seen = set()
            h2, l2 = [], []
            for h, lab in zip(handles, labels):
                if lab not in seen:
                    seen.add(lab)
                    h2.append(h)
                    l2.append(lab)
            plt.legend(h2, l2, loc="best", fontsize=8, frameon=True)

            plt.tight_layout()
            plt.savefig(fpath, dpi=150)
            plt.close(fig)
        else:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection="3d")

            for cl in range(k):
                mask = labels_stream_plot == cl
                if np.any(mask):
                    ax.scatter(
                        Zs[mask, 0],
                        Zs[mask, 1],
                        Zs[mask, 2],
                        c=colors[cl],
                        s=8,
                        alpha=0.15,
                        marker=VIZ_STREAM_MARKER,
                        label=f"Stream cl {cl}",
                    )

            for cl in range(k):
                mask = labels_cloud == cl
                if np.any(mask):
                    ax.scatter(
                        Zc[mask, 0],
                        Zc[mask, 1],
                        Zc[mask, 2],
                        c=colors[cl],
                        s=55,
                        alpha=0.95,
                        marker=VIZ_CLOUD_MARKER,
                        label=f"Cloud cl {cl}",
                    )

            ax.set_title(f"Stream vs Cloud ({VIZ_REDUCTION_METHOD} {dims}D) | K={k}")
            ax.set_xlabel("Comp 1")
            ax.set_ylabel("Comp 2")
            ax.set_zlabel("Comp 3")

            handles, labels = ax.get_legend_handles_labels()
            seen = set()
            h2, l2 = [], []
            for h, lab in zip(handles, labels):
                if lab not in seen:
                    seen.add(lab)
                    h2.append(h)
                    l2.append(lab)
            ax.legend(h2, l2, loc="best", fontsize=8, frameon=True)

            plt.tight_layout()
            plt.savefig(fpath, dpi=150)
            plt.close(fig)

        out["stream_vs_cloud_plot"] = fpath

    out["viz_k"] = int(k)
    out["viz_dims"] = int(dims)
    out["viz_scaling"] = bool(use_scaling)
    out["viz_mode"] = mode

    return out
