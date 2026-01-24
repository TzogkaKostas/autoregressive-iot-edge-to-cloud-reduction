import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="input_data/DATASET_CMA_CGM_NERVAL_5min.csv",
    )

    parser.add_argument(
        "-p",
        "--lags_p",
        dest="p",
        type=int,
        default=5,
    )

    parser.add_argument(
        "-k",
        "--buffer_size_k",
        dest="k",
        type=int,
        default=40,
    )

    parser.add_argument(
        "-d",
        "--threshold_d",
        dest="d",
        type=float,
        default=2,
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed (python + numpy + sklearn).",
    )

    return parser.parse_args()
