#!/usr/bin/env python3
"""Generate Chapter 9 result tables directly inside thesis_en.tex."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RUN_COLUMNS = [
    "run_dir",
    "lags_p",
    "buffer_k",
    "threshold_d",
    "seed",
    "learning_rate",
    "eta0",
    "cluster_k",
    "columns_tag",
    "columns_count",
    "ARI",
    "stored_fraction",
    "n_cloud",
    "n_stream",
    "checks",
    "divergences",
    "simulation_duration",
    "pca_stream_cloud_plot",
]

DEFAULT_COLUMNS_TAG = "Fall"
REPEATED_SEED_VALUES = [2, 47, 123, 253, 1022, 1151, 1293923, 1543534, 9382183, 123213213]
PAPER_STYLE_P_VALUES = [1, 3, 10, 15]
PAPER_STYLE_K_VALUES = [10, 20, 40, 80]
PAPER_STYLE_D_VALUES = [0.1, 0.5, 1.0, 2.0, 3.0]
LEARNING_RATE_VALUES = ["adaptive", "invscaling"]
ETA0_VALUES = [0.0005, 0.001, 0.01]
FEATURE_SET_TAGS = ["F12", "F14", "F15", "F20", "F4", "F5", "F6", "F9", DEFAULT_COLUMNS_TAG]
FEATURE_SET_DESCRIPTIONS = {
    "F6": "Stationary variables",
    "F15": "Stationary + seasonal variables",
    "F20": "Stationary + trend/drift variables",
    "F9": "Seasonal variables",
    "F14": "Trend/drift variables",
    "F4": "Top 4 by ADF statistic",
    "F12": "Top 12 by ADF statistic",
    "F5": r"Top 5 by KPSS \(p\)-value",
    DEFAULT_COLUMNS_TAG: "All variables",
}
DEFAULT_FIELD_MAP = {
    "lags_p": "LAGS_P",
    "buffer_k": "BUFFER_SIZE_K",
    "threshold_d": "THRESHOLD_D",
    "seed": "SEED",
    "learning_rate": "LEARNING_RATE",
    "eta0": "ETA0",
    "cluster_k": "CLUSTER_K",
}
GENERATED_BLOCKS = [
    "RESULTS_CORE_TABLES",
    "RESULTS_LEARNING_TABLES",
    "RESULTS_LEARNING_CONTEXT",
    "RESULTS_CLUSTER_ROWS",
    "RESULTS_CLUSTER_CONTEXT",
    "RESULTS_COLUMNS_ROWS",
    "RESULTS_COLUMNS_CONTEXT",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("../msc_thesis_experiments/experiments"),
    )
    parser.add_argument(
        "--default-config",
        type=Path,
        default=Path("config/config.json"),
    )
    parser.add_argument(
        "--thesis-path",
        type=Path,
        default=Path("msc_thesis/MScThesisLaTeXTemplate/english/thesis_en.tex"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("msc_thesis/MScThesisLaTeXTemplate/english/figures/generated"),
    )
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=Path("msc_thesis/MScThesisLaTeXTemplate/english/generated"),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_runs(experiments_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for run_info_path in sorted(experiments_dir.rglob("run_info.json")):
        config_path = run_info_path.parent / "config.json"
        if not config_path.exists():
            continue

        run_info = load_json(run_info_path)
        config = load_json(config_path)
        if not run_info or not config:
            continue

        evaluation = run_info.get("evaluation", {})
        sim_stats = run_info.get("simulation_stats", {})
        viz_plots = run_info.get("viz_info", {}).get("plots", {})
        name_parts = run_info_path.parent.name.split("_")
        columns_tag = name_parts[3] if len(name_parts) > 3 else "unknown"
        used_columns = config.get("SIMULATION_USED_COLUMNS", [])

        rows.append(
            {
                "run_dir": str(run_info_path.parent),
                "lags_p": config.get("LAGS_P"),
                "buffer_k": config.get("BUFFER_SIZE_K"),
                "threshold_d": config.get("THRESHOLD_D"),
                "seed": config.get("SEED"),
                "learning_rate": config.get("LEARNING_RATE"),
                "eta0": config.get("ETA0"),
                "cluster_k": config.get("CLUSTER_K"),
                "columns_tag": columns_tag,
                "columns_count": len(used_columns) if isinstance(used_columns, list) else np.nan,
                "ARI": evaluation.get("ARI"),
                "stored_fraction": evaluation.get("stored_fraction"),
                "n_cloud": evaluation.get("n_cloud"),
                "n_stream": evaluation.get("n_stream"),
                "checks": sim_stats.get("num_divergence_checks"),
                "divergences": sim_stats.get("num_divergences"),
                "simulation_duration": sim_stats.get("simulation_duration"),
                "pca_stream_cloud_plot": viz_plots.get("stream_cloud_comparison"),
            }
        )

    if not rows:
        return pd.DataFrame(columns=RUN_COLUMNS)

    df = pd.DataFrame(rows)
    numeric_columns = [
        "lags_p",
        "buffer_k",
        "threshold_d",
        "seed",
        "eta0",
        "cluster_k",
        "columns_count",
        "ARI",
        "stored_fraction",
        "n_cloud",
        "n_stream",
        "checks",
        "divergences",
        "simulation_duration",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def fmt_compact(value: object, digits: int = 3) -> str:
    if is_missing(value):
        return "--"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return latex_escape(str(value))
    if abs(num - round(num)) < 1e-12:
        return str(int(round(num)))
    return f"{num:.{digits}f}".rstrip("0").rstrip(".")


def fmt_fixed(value: object, digits: int) -> str:
    if is_missing(value):
        return "--"
    return f"{float(value):.{digits}f}"


def fmt_grid_value(value: object, digits: int) -> str:
    if is_missing(value):
        return "--"
    return fmt_fixed(value, digits)


def fmt_math_set(values: pd.Series, digits: int = 3) -> str:
    clean = pd.Series(values).dropna().drop_duplicates().sort_values()
    if clean.empty:
        return "--"
    labels = [fmt_compact(value, digits) for value in clean]
    if len(labels) == 1:
        return labels[0]
    return r"\{" + ", ".join(labels) + r"\}"


def fmt_math_assignment(symbol: str, values: pd.Series, digits: int = 3) -> str:
    clean = pd.Series(values).dropna().drop_duplicates().sort_values()
    if clean.empty:
        return rf"\({symbol}=--\)"
    labels = [fmt_compact(value, digits) for value in clean]
    if len(labels) == 1:
        return rf"\({symbol}={labels[0]}\)"
    return rf"\({symbol}\in\{{{', '.join(labels)}\}}\)"


def fmt_texttt_set(values: pd.Series) -> str:
    clean = pd.Series(values).dropna().astype(str).drop_duplicates().sort_values()
    if clean.empty:
        return "--"
    labels = [rf"\texttt{{{latex_escape(value)}}}" for value in clean]
    if len(labels) == 1:
        return labels[0]
    return r"\{" + ", ".join(labels) + r"\}"


def fmt_compression_rate(stored_fraction: object) -> str:
    if is_missing(stored_fraction):
        return "--"
    return fmt_fixed(1.0 - float(stored_fraction), 3)


def feature_set_label(value: object) -> str:
    if is_missing(value):
        return "--"
    value_str = str(value)
    return "All" if value_str == DEFAULT_COLUMNS_TAG else latex_escape(value_str)


def feature_set_description(value: object) -> str:
    if is_missing(value):
        return "--"
    return FEATURE_SET_DESCRIPTIONS.get(str(value), latex_escape(str(value)))


def feature_set_context(values: pd.Series) -> str:
    clean = [str(value) for value in values.dropna().unique()]
    if not clean:
        return "the selected feature set"
    if len(clean) == 1 and clean[0] == DEFAULT_COLUMNS_TAG:
        return "all dataset variables"
    if len(clean) == 1:
        return rf"feature set \texttt{{{feature_set_label(clean[0])}}}"
    return "the selected feature sets"


def field_latex(field: str) -> str:
    labels = {
        "threshold_d": r"\(d\)",
        "buffer_k": r"\(k\)",
        "lags_p": r"\(p\)",
        "learning_rate": r"\texttt{LEARNING\_RATE}",
        "eta0": r"\(\eta_0\)",
    }
    return labels.get(field, latex_escape(field))


def field_value_latex(field: str, value: object) -> str:
    if field == "learning_rate":
        return rf"\texttt{{{latex_escape(str(value))}}}"
    return rf"\({fmt_compact(value, 6)}\)"


def field_assignment_latex(field: str, value: object) -> str:
    if field == "learning_rate":
        return rf"\texttt{{LEARNING\_RATE}}=\texttt{{{latex_escape(str(value))}}}"
    symbol = {"threshold_d": "d", "buffer_k": "k", "lags_p": "p"}.get(field, field)
    return rf"\({symbol}={fmt_compact(value, 6)}\)"


def label_value(value: object) -> str:
    if is_missing(value):
        return "na"
    return fmt_compact(value, 6).replace("-", "m").replace(".", "p")


def default_reference_sentence(default_cfg: dict) -> str:
    return (
        rf"\((p,k,d)=({fmt_compact(default_cfg.get('LAGS_P'), 0)},"
        rf"{fmt_compact(default_cfg.get('BUFFER_SIZE_K'), 0)},"
        rf"{fmt_compact(default_cfg.get('THRESHOLD_D'), 3)})\), "
        rf"\(seed={fmt_compact(default_cfg.get('SEED'), 0)}\), "
        rf"\texttt{{LEARNING\_RATE}}=\texttt{{{latex_escape(str(default_cfg.get('LEARNING_RATE')))}}}, "
        rf"\(\eta_0={fmt_compact(default_cfg.get('ETA0'), 6)}\), "
        rf"\(K={fmt_compact(default_cfg.get('CLUSTER_K'), 0)}\), "
        "and all dataset variables"
    )


def dedupe_latest(df: pd.DataFrame, key_columns: list[str]) -> pd.DataFrame:
    return df.sort_values("run_dir").drop_duplicates(key_columns, keep="last")


def numeric_grid_filter(df: pd.DataFrame, column: str, values: list[float | int]) -> pd.Series:
    series = pd.to_numeric(df[column], errors="coerce")
    mask = pd.Series(False, index=df.index)
    for value in values:
        mask |= np.isclose(series, float(value), atol=1e-12)
    return mask


def filter_default_profile(df: pd.DataFrame, default_cfg: dict, exclude: set[str]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for field, config_key in DEFAULT_FIELD_MAP.items():
        if field in exclude or field not in df.columns:
            continue
        target = default_cfg.get(config_key)
        if field == "learning_rate":
            mask &= df[field].astype(str) == str(target)
        else:
            mask &= np.isclose(pd.to_numeric(df[field], errors="coerce"), float(target), atol=1e-12)
    if "columns_tag" not in exclude and "columns_tag" in df.columns:
        mask &= df["columns_tag"].astype(str) == DEFAULT_COLUMNS_TAG
    return df.loc[mask].copy()


def add_result_metrics(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["compression_rate"] = 1.0 - result["stored_fraction"]
    return result


def grouped_metric_frame(source: pd.DataFrame, pair: tuple[str, str]) -> pd.DataFrame:
    return (
        source.groupby(list(pair), dropna=False)
        .agg(
            ARI=("ARI", "mean"),
            compression_rate=("compression_rate", "mean"),
            divergences=("divergences", "mean"),
            runs=("run_dir", "count"),
        )
        .reset_index()
    )


def core_parameter_source(df: pd.DataFrame, default_cfg: dict) -> pd.DataFrame:
    source = filter_default_profile(
        df,
        default_cfg,
        exclude={"lags_p", "buffer_k", "threshold_d", "seed"},
    )
    source = source.dropna(subset=["lags_p", "buffer_k", "threshold_d", "ARI", "stored_fraction"])
    source = source.loc[
        numeric_grid_filter(source, "lags_p", PAPER_STYLE_P_VALUES)
        & numeric_grid_filter(source, "buffer_k", PAPER_STYLE_K_VALUES)
        & numeric_grid_filter(source, "threshold_d", PAPER_STYLE_D_VALUES)
        & numeric_grid_filter(source, "seed", REPEATED_SEED_VALUES)
    ].copy()
    source = source.loc[source["buffer_k"] > source["lags_p"]]
    source = dedupe_latest(
        source,
        [
            "lags_p",
            "buffer_k",
            "threshold_d",
            "seed",
            "learning_rate",
            "eta0",
            "cluster_k",
            "columns_tag",
        ],
    )
    return add_result_metrics(source)


def learning_source(df: pd.DataFrame, default_cfg: dict) -> pd.DataFrame:
    source = filter_default_profile(
        df,
        default_cfg,
        exclude={"learning_rate", "eta0", "seed"},
    )
    source = source.loc[
        source["learning_rate"].isin(LEARNING_RATE_VALUES)
        & numeric_grid_filter(source, "eta0", ETA0_VALUES)
        & numeric_grid_filter(source, "seed", REPEATED_SEED_VALUES)
    ].dropna(subset=["learning_rate", "eta0", "ARI", "stored_fraction"])
    source = dedupe_latest(
        source,
        [
            "lags_p",
            "buffer_k",
            "threshold_d",
            "cluster_k",
            "columns_tag",
            "learning_rate",
            "eta0",
            "seed",
        ],
    )
    return add_result_metrics(source)


def columns_source(df: pd.DataFrame, default_cfg: dict) -> pd.DataFrame:
    source = filter_default_profile(
        df,
        default_cfg,
        exclude={"columns_tag", "seed"},
    )
    source = source.loc[
        source["columns_tag"].isin(FEATURE_SET_TAGS)
        & numeric_grid_filter(source, "seed", REPEATED_SEED_VALUES)
    ].dropna(subset=["columns_tag", "ARI", "stored_fraction"])
    source = dedupe_latest(
        source,
        [
            "lags_p",
            "buffer_k",
            "threshold_d",
            "learning_rate",
            "eta0",
            "cluster_k",
            "columns_tag",
            "seed",
        ],
    )
    return add_result_metrics(source)


def distance_from_default(values: dict[str, object], default_cfg: dict) -> float:
    distance = 0.0
    for field, actual in values.items():
        if field == "columns_tag":
            if str(actual) != DEFAULT_COLUMNS_TAG:
                distance += 1.0
            continue
        if field == "learning_rate":
            if str(actual) != str(default_cfg.get("LEARNING_RATE")):
                distance += 1.0
            continue
        default_value = default_cfg.get(DEFAULT_FIELD_MAP[field])
        if is_missing(actual) or default_value is None:
            continue
        distance += abs(float(actual) - float(default_value)) / max(abs(float(default_value)), 1.0)
    return distance


def select_cluster_k_source(df: pd.DataFrame, default_cfg: dict) -> pd.DataFrame:
    fixed_fields = ["lags_p", "buffer_k", "threshold_d", "seed", "learning_rate", "eta0", "columns_tag"]
    source = df.dropna(subset=["cluster_k", "ARI", "stored_fraction"]).copy()
    candidates: list[tuple[int, float, float, float, pd.DataFrame]] = []

    for key, group in source.groupby(fixed_fields, dropna=False):
        selected = dedupe_latest(group, fixed_fields + ["cluster_k"]).sort_values("cluster_k")
        cluster_count = selected["cluster_k"].nunique()
        if cluster_count < 2:
            continue

        distance = distance_from_default(dict(zip(fixed_fields, key)), default_cfg)
        candidates.append(
            (
                cluster_count,
                -distance,
                selected["ARI"].mean(),
                -selected["stored_fraction"].mean(),
                selected,
            )
        )

    if not candidates:
        return pd.DataFrame(columns=df.columns)

    candidates.sort(reverse=True)
    return candidates[0][4]


def render_longtable_matrix(
    grouped: pd.DataFrame,
    row_field: str,
    col_field: str,
    metric: str,
    caption: str,
    label: str,
    row_values: list[object],
    col_values: list[object],
    digits: int,
) -> str:
    first_col_spec = "l" if row_field == "learning_rate" else "r"
    colspec = first_col_spec + "r" * len(col_values)
    lookup = {(row[row_field], row[col_field]): row[metric] for _, row in grouped.iterrows()}
    header = (
        field_latex(row_field)
        + " / "
        + field_latex(col_field)
        + "".join(f" & {field_value_latex(col_field, value)}" for value in col_values)
        + r" \\"
    )

    lines = [
        r"\begin{center}",
        r"\scriptsize",
        rf"\begin{{longtable}}{{@{{}}{colspec}@{{}}}}",
        rf"\caption{{{caption}}}\label{{{label}}}\\",
        r"\hline",
        header,
        r"\hline",
        r"\endfirsthead",
        r"\hline",
        header,
        r"\hline",
        r"\endhead",
    ]
    for row_value in row_values:
        cells = [fmt_grid_value(lookup.get((row_value, col_value)), digits) for col_value in col_values]
        lines.append(field_value_latex(row_field, row_value) + "".join(f" & {cell}" for cell in cells) + r" \\")
    lines.extend([r"\hline", r"\end{longtable}", r"\end{center}"])
    return "\n".join(lines)


def render_metric_subtable(
    grouped: pd.DataFrame,
    row_field: str,
    col_field: str,
    metric: str,
    fixed_field: str,
    fixed_value: object,
    row_values: list[object],
    col_values: list[object],
    digits: int,
    width_fraction: float,
) -> str:
    header = (
        field_latex(row_field)
        + " / "
        + field_latex(col_field)
        + "".join(f" & {field_value_latex(col_field, value)}" for value in col_values)
        + r" \\"
    )
    lookup = {(row[row_field], row[col_field]): row[metric] for _, row in grouped.iterrows()}
    colspec = "r" + "r" * len(col_values)

    lines = [
        rf"\begin{{subtable}}[t]{{{width_fraction:.3f}\linewidth}}",
        r"\centering",
        rf"\caption{{{field_assignment_latex(fixed_field, fixed_value)}}}",
        r"\begingroup",
        r"\setlength{\tabcolsep}{1pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{colspec}@{{}}}}",
        r"\hline",
        header,
        r"\hline",
    ]
    for row_value in row_values:
        cells = [fmt_grid_value(lookup.get((row_value, col_value)), digits) for col_value in col_values]
        lines.append(field_value_latex(row_field, row_value) + "".join(f" & {cell}" for cell in cells) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular*}",
            r"\endgroup",
            r"\end{subtable}",
        ]
    )
    return "\n".join(lines)


def append_horizontal_metric_tables(
    lines: list[str],
    source: pd.DataFrame,
    pair: tuple[str, str],
    fixed_field: str,
    fixed_values: list[object],
    row_values: list[object],
    col_values: list[object],
    prefix: str,
    pair_caption: str,
    subsection_title: str,
    subsection_text: str,
    post_text: str,
    metric_specs: list[tuple[str, str, str, int]],
) -> int:
    lines.extend(["", subsection_title, "", subsection_text, ""])

    grouped_by_fixed: list[tuple[object, pd.DataFrame]] = []
    total_cells = 0
    for fixed_value in fixed_values:
        selected = source.loc[np.isclose(source[fixed_field], float(fixed_value), atol=1e-12)]
        grouped = grouped_metric_frame(selected, pair)
        if grouped.empty:
            continue
        grouped_by_fixed.append((fixed_value, grouped))
        total_cells += len(grouped)

    width_fraction = min(0.245, 0.97 / max(len(grouped_by_fixed), 1))
    for metric, metric_caption, metric_label, digits in metric_specs:
        lines.extend(
            [
                r"\begin{table}[H]",
                r"\centering",
                r"\tiny",
                rf"\caption{{{metric_caption} by {pair_caption}, grouped by {field_latex(fixed_field)}.}}",
                rf"\label{{tbl:{prefix}_by_{fixed_field}_{metric_label}}}",
            ]
        )
        for index, (fixed_value, grouped) in enumerate(grouped_by_fixed):
            lines.append(
                render_metric_subtable(
                    grouped,
                    pair[0],
                    pair[1],
                    metric,
                    fixed_field,
                    fixed_value,
                    row_values,
                    col_values,
                    digits,
                    width_fraction,
                )
            )
            if index != len(grouped_by_fixed) - 1:
                lines.append(r"\hfill")
        lines.extend([r"\end{table}", ""])

    lines.extend([post_text, ""])
    return total_cells


def render_core_tables(source: pd.DataFrame) -> tuple[str, int]:
    if source.empty:
        return "% No pairwise parameter result data available.", 0

    metric_specs = [
        ("ARI", "Average ARI", "ari", 3),
        ("compression_rate", "Average compression rate", "compression", 3),
        ("divergences", "Average number of divergences", "divergences", 1),
    ]
    lines = [
        "% Derived pairwise parameter result tables",
        "% Each cell is an average over repeated seeds for one exact p,k,d configuration.",
    ]
    total = 0
    total += append_horizontal_metric_tables(
        lines,
        source,
        ("threshold_d", "buffer_k"),
        "lags_p",
        PAPER_STYLE_P_VALUES,
        PAPER_STYLE_D_VALUES,
        PAPER_STYLE_K_VALUES,
        "dk",
        r"\(d\) and \(k\)",
        r"\subsection{Divergence Threshold and Buffer Size \texorpdfstring{\((d,k)\)}{(d,k)}}",
        r"The following tables report how the divergence threshold \(d\) and buffer size \(k\) affect ARI, compression rate, and the average number of divergences. For each metric, the fixed lag-order tables are arranged horizontally, and each cell averages only over the repeated seed executions for the corresponding exact configuration.",
        r"The \((d,k)\) results show the expected sensitivity pattern. Smaller thresholds generally increase the number of divergences, while larger thresholds yield fewer divergences and slightly higher compression. The strongest all-variable ARI values occur for moderate buffer size, especially \(k=40\), and for the lower lag orders. Even these best values remain moderate, so the threshold and buffer size should be chosen by balancing similarity against the retained storage ratio.",
        metric_specs,
    )
    total += append_horizontal_metric_tables(
        lines,
        source,
        ("lags_p", "buffer_k"),
        "threshold_d",
        PAPER_STYLE_D_VALUES,
        PAPER_STYLE_P_VALUES,
        PAPER_STYLE_K_VALUES,
        "pk",
        r"\(p\) and \(k\)",
        r"\subsection{Lag Order and Buffer Size \texorpdfstring{\((p,k)\)}{(p,k)}}",
        r"The following tables report how the temporal context length \(p\) and buffer size \(k\) interact through ARI, compression rate, and the average number of divergences. For each metric, the fixed-threshold tables are arranged horizontally, and each cell averages only over repeated seed executions. Cells marked with ``--'' correspond to omitted configurations because the buffer size must be greater than the lag order, i.e., \(k>p\).",
        r"The \((p,k)\) results indicate that increasing the lag order does not monotonically improve similarity. Across thresholds, \(p=1\) and \(p=3\) are usually more competitive than larger temporal contexts, while \(k=40\) gives the most consistent ARI gains. Larger buffers reduce the retained-storage ratio less aggressively, and larger lag orders often increase divergence frequency without a corresponding ARI improvement.",
        metric_specs,
    )
    total += append_horizontal_metric_tables(
        lines,
        source,
        ("lags_p", "threshold_d"),
        "buffer_k",
        PAPER_STYLE_K_VALUES,
        PAPER_STYLE_P_VALUES,
        PAPER_STYLE_D_VALUES,
        "pd",
        r"\(p\) and \(d\)",
        r"\subsection{Lag Order and Divergence Threshold \texorpdfstring{\((p,d)\)}{(p,d)}}",
        r"The following tables report how the temporal context length \(p\) and divergence threshold \(d\) interact through ARI, compression rate, and the average number of divergences. For each metric, the fixed-buffer tables are arranged horizontally, and each cell averages only over repeated seed executions. Cells marked with ``--'' correspond to omitted configurations because the buffer size must be greater than the lag order, i.e., \(k>p\).",
        r"The \((p,d)\) results indicate that the threshold must be interpreted together with the lag order and buffer size. Higher thresholds usually reduce divergence frequency and improve compression, but they do not guarantee higher ARI for every lag order. The clearest ARI gains appear for \(p \in \{1,3\}\) with \(k=40\) and \(d \in \{2,3\}\); for larger lag orders, increasing \(d\) has a weaker and less stable effect on similarity.",
        metric_specs,
    )
    return "\n".join(lines), total


def render_learning_tables(source: pd.DataFrame) -> tuple[str, int]:
    if source.empty:
        return "% No learning-rate result data available.", 0

    grouped = grouped_metric_frame(source, ("learning_rate", "eta0"))
    metric_specs = [
        ("divergences", "Average number of divergences", "divergences", 1),
        ("compression_rate", "Average compression rate", "compression", 3),
        ("ARI", "Average ARI", "ari", 3),
    ]
    lines = [
        "% Derived learning-rate/eta0 result tables",
        "% Rows are learning-rate rules and columns are eta0 values.",
    ]
    for metric, caption, label, digits in metric_specs:
        lines.append(
            render_longtable_matrix(
                grouped,
                "learning_rate",
                "eta0",
                metric,
                f"{caption} by \\texttt{{LEARNING\\_RATE}} and \\(\\eta_0\\).",
                f"tbl:learning_eta0_{label}",
                LEARNING_RATE_VALUES,
                ETA0_VALUES,
                digits,
            )
        )
        lines.append("")
    return "\n".join(lines).rstrip(), len(grouped)


def render_learning_context(default_cfg: dict) -> str:
    return "\n\n".join(
        [
            "Rows correspond to the learning-rate rule and columns correspond to \\(\\eta_0\\). Each cell reports the arithmetic mean over ten independent executions that differ only in the random seed.",
            "Unless otherwise stated, this chapter uses the default reference configuration. "
            f"The reference setting is {default_reference_sentence(default_cfg)}. "
            "When a table uses a non-default value, that value is stated in the row label, caption, or accompanying description.",
        ]
    )


def render_cluster_rows(selected: pd.DataFrame) -> str:
    if selected.empty:
        return "-- & -- & -- & -- \\\\"

    lines = []
    for _, row in selected.sort_values("cluster_k").iterrows():
        lines.append(
            f"{fmt_compact(row.get('cluster_k'), 0)}"
            f" & {fmt_fixed(row.get('ARI'), 3)}"
            f" & {fmt_compression_rate(row.get('stored_fraction'))}"
            f" & {fmt_compact(row.get('divergences'), 0)} \\\\"
        )
    return "\n".join(lines)


def render_cluster_context(selected: pd.DataFrame) -> str:
    if selected.empty:
        return "% No cluster-K sweep context available."
    return (
        r"The table varies only the \texttt{CLUSTER\_K} value. "
        rf"The underlying reduction result is fixed at {fmt_math_assignment('p', selected['lags_p'], 0)}, "
        rf"{fmt_math_assignment('k', selected['buffer_k'], 0)}, "
        rf"{fmt_math_assignment('d', selected['threshold_d'], 3)}, "
        rf"{fmt_math_assignment('seed', selected['seed'], 0)}, "
        rf"\texttt{{LEARNING\_RATE}}={fmt_texttt_set(selected['learning_rate'])}, "
        rf"\(\eta_0={fmt_math_set(selected['eta0'], 6)}\), "
        rf"and {feature_set_context(selected['columns_tag'])}. "
        r"Each row therefore corresponds to a separate evaluation of the same reduced dataset under a different \(K\) value. "
        r"The compression rate and number of divergences remain unchanged because \(K\) is used only during evaluation, while the ARI differences reflect the selected clustering granularity."
    )


def render_columns_rows(source: pd.DataFrame) -> str:
    if source.empty:
        return "-- & -- & -- & -- & -- \\\\"

    grouped = (
        source.groupby("columns_tag", dropna=False)
        .agg(
            ARI=("ARI", "mean"),
            compression_rate=("compression_rate", "mean"),
            divergences=("divergences", "mean"),
        )
        .reset_index()
    )
    order = {tag: index for index, tag in enumerate(FEATURE_SET_TAGS)}
    grouped["sort_order"] = grouped["columns_tag"].map(lambda tag: order.get(tag, len(order)))
    grouped = grouped.sort_values(["sort_order", "columns_tag"])

    lines = []
    for _, row in grouped.iterrows():
        lines.append(
            f"{feature_set_label(row.get('columns_tag'))}"
            f" & {feature_set_description(row.get('columns_tag'))}"
            f" & {fmt_fixed(row.get('ARI'), 3)}"
            f" & {fmt_fixed(row.get('compression_rate'), 3)}"
            f" & {fmt_fixed(row.get('divergences'), 1)} \\\\"
        )
    return "\n".join(lines)


def render_columns_context(source: pd.DataFrame) -> str:
    if source.empty:
        return "% No feature-subset sweep context available."
    return (
        r"The table varies only the \texttt{SIMULATION\_USED\_COLUMNS} option. "
        rf"The selected runs use {fmt_math_assignment('p', source['lags_p'], 0)}, "
        rf"{fmt_math_assignment('k', source['buffer_k'], 0)}, "
        rf"{fmt_math_assignment('d', source['threshold_d'], 3)}, "
        "the ten repeated seed values, "
        rf"\texttt{{LEARNING\_RATE}}={fmt_texttt_set(source['learning_rate'])}, "
        rf"\(\eta_0={fmt_math_set(source['eta0'], 6)}\), "
        rf"and number of clusters {fmt_math_assignment('K', source['cluster_k'], 0)}. "
        "Each row reports the arithmetic mean over ten independent executions that differ only in the random seed. "
        "Feature selection has a clear effect on ARI, while storage and divergence behavior remain close to the fixed configuration."
    )


def copy_cluster_figure(selected: pd.DataFrame, figure_dir: Path) -> Path | None:
    if selected.empty:
        return None
    figure_dir.mkdir(parents=True, exist_ok=True)
    k4 = selected.loc[np.isclose(selected["cluster_k"], 4, atol=1e-12)]
    row = k4.iloc[0] if not k4.empty else selected.sort_values(["ARI", "cluster_k"], ascending=[False, True]).iloc[0]
    plot_path = row.get("pca_stream_cloud_plot")
    if not plot_path:
        return None
    src = Path(str(plot_path))
    if not src.exists():
        return None
    dst = figure_dir / "cluster_k_4_stream_cloud_comparison_pca2d.png"
    shutil.copy2(src, dst)
    return dst


def replace_generated_block(text: str, name: str, content: str) -> str:
    pattern = re.compile(
        rf"(?ms)^([ \t]*)% BEGIN GENERATED: {re.escape(name)}\n.*?^[ \t]*% END GENERATED: {re.escape(name)}$"
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Could not find generated block {name} in thesis file.")

    indent = match.group(1)
    replacement_lines = [f"{indent}% BEGIN GENERATED: {name}"]
    stripped = content.strip("\n")
    if stripped:
        for line in stripped.splitlines():
            replacement_lines.append(indent + line if line else "")
    replacement_lines.append(f"{indent}% END GENERATED: {name}")
    replacement = "\n".join(replacement_lines)
    return text[: match.start()] + replacement + text[match.end() :]


def update_thesis_file(thesis_path: Path, replacements: dict[str, str]) -> None:
    text = thesis_path.read_text(encoding="utf-8")
    for name in GENERATED_BLOCKS:
        text = replace_generated_block(text, name, replacements[name])
    thesis_path.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")


def remove_generated_tex_files(generated_dir: Path) -> list[Path]:
    if not generated_dir.exists():
        return []
    removed: list[Path] = []
    for path in sorted(generated_dir.glob("*.tex")):
        path.unlink()
        removed.append(path)
    return removed


def main() -> None:
    args = parse_args()
    default_cfg = load_json(args.default_config)
    df = load_runs(args.experiments_dir)

    core_source = core_parameter_source(df, default_cfg)
    learning_data = learning_source(df, default_cfg)
    cluster_data = select_cluster_k_source(df, default_cfg)
    columns_data = columns_source(df, default_cfg)

    core_tables_tex, core_cell_count = render_core_tables(core_source)
    learning_tables_tex, learning_cell_count = render_learning_tables(learning_data)
    learning_context_tex = render_learning_context(default_cfg)
    cluster_rows_tex = render_cluster_rows(cluster_data)
    cluster_context_tex = render_cluster_context(cluster_data)
    columns_rows_tex = render_columns_rows(columns_data)
    columns_context_tex = render_columns_context(columns_data)

    update_thesis_file(
        args.thesis_path,
        {
            "RESULTS_CORE_TABLES": core_tables_tex,
            "RESULTS_LEARNING_TABLES": learning_tables_tex,
            "RESULTS_LEARNING_CONTEXT": learning_context_tex,
            "RESULTS_CLUSTER_ROWS": cluster_rows_tex,
            "RESULTS_CLUSTER_CONTEXT": cluster_context_tex,
            "RESULTS_COLUMNS_ROWS": columns_rows_tex,
            "RESULTS_COLUMNS_CONTEXT": columns_context_tex,
        },
    )
    figure_path = copy_cluster_figure(cluster_data, args.figure_dir)
    removed_files = remove_generated_tex_files(args.generated_dir)

    print(f"Loaded {len(df)} runs from {args.experiments_dir}")
    print(f"Updated {args.thesis_path}")
    print(f"Embedded core-parameter tables ({core_cell_count} averaged cells)")
    print(f"Embedded learning-rate tables ({learning_cell_count} averaged cells)")
    print(f"Embedded cluster-K table ({len(cluster_data)} rows)")
    print(f"Embedded feature-subset table ({columns_data['columns_tag'].nunique() if not columns_data.empty else 0} rows)")
    if figure_path is not None:
        print(f"Copied cluster-K PCA figure to {figure_path}")
    if removed_files:
        print(f"Removed {len(removed_files)} obsolete generated LaTeX fragments from {args.generated_dir}")


if __name__ == "__main__":
    main()
