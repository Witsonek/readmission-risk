import numpy as np
import pandas as pd


def threshold_counts(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    """Compute confusion counts for every distinct decision boundary."""
    y = np.asarray(y_true)
    p = np.asarray(scores, dtype=float)

    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("Labels and scores must be aligned 1D arrays.")

    if len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("Nonempty binary labels are required.")

    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Scores must be finite and between zero and one.")

    y = y.astype(int)
    order = np.argsort(-p, kind="stable")
    sorted_scores = p[order]
    sorted_y = y[order]

    # Evaluate after all observations sharing the same score enter.
    ends = np.r_[
        np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]),
        len(y) - 1,
    ]

    cumulative_tp = np.cumsum(sorted_y)
    tp = np.r_[0, cumulative_tp[ends]]
    alarms = np.r_[0, ends + 1]
    fp = alarms - tp

    positives = int(y.sum())
    negatives = len(y) - positives

    # A finite threshold above one represents "alert nobody".
    thresholds = np.r_[
        np.nextafter(1.0, np.inf),
        sorted_scores[ends],
    ]

    return pd.DataFrame(
        {
            "threshold": thresholds,
            "tn": negatives - fp,
            "fp": fp,
            "fn": positives - tp,
            "tp": tp,
            "alarms": alarms,
        }
    )


def add_costs(
    counts: pd.DataFrame,
    k: float,
) -> pd.DataFrame:
    """Add metrics using FP cost 1 and FN cost k."""
    if not np.isfinite(k) or k <= 0:
        raise ValueError("k must be positive and finite.")

    table = counts.copy()
    n = (
        table.iloc[0][["tn", "fp", "fn", "tp"]].sum()
    )

    tp = table["tp"].to_numpy(dtype=float)
    alarms = table["alarms"].to_numpy(dtype=float)
    positives = (table["tp"] + table["fn"]).to_numpy(dtype=float)

    table["precision"] = np.divide(
        tp,
        alarms,
        out=np.zeros_like(tp),
        where=alarms > 0,
    )
    table["recall"] = np.divide(
        tp,
        positives,
        out=np.zeros_like(tp),
        where=positives > 0,
    )
    table["alarms_per_1000"] = 1000 * table["alarms"] / n
    table["total_cost"] = table["fp"] + k * table["fn"]
    table["cost_per_1000"] = 1000 * table["total_cost"] / n

    return table


def best_threshold(cost_table: pd.DataFrame) -> pd.Series:
    """Minimize cost, breaking exact ties toward fewer alerts."""
    return cost_table.sort_values(
        ["total_cost", "alarms"],
        ascending=[True, True],
        kind="stable",
    ).iloc[0].copy()


def sensitivity_analysis(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_ratios: tuple[float, ...] = (2, 5, 10, 20),
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    """Compare empirical thresholds and trivial alerting strategies."""
    counts = threshold_counts(y_true, scores)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives

    rows = []
    curves = {}

    for k in cost_ratios:
        table = add_costs(counts, k)
        best = best_threshold(table)
        curves[k] = table

        near_optimal = table.loc[
            table["total_cost"] <= best["total_cost"] * 1.01
        ]

        row = best.to_dict()
        row.update(
            {
                "k": k,
                "theoretical_threshold": 1 / (1 + k),
                "none_cost_per_1000": 1000 * k * positives / n,
                "all_cost_per_1000": 1000 * negatives / n,
                "near_optimal_min_threshold": (
                    near_optimal["threshold"].min()
                ),
                "near_optimal_max_threshold": (
                    near_optimal["threshold"].max()
                ),
                "near_optimal_min_alarms_per_1000": (
                    near_optimal["alarms_per_1000"].min()
                ),
                "near_optimal_max_alarms_per_1000": (
                    near_optimal["alarms_per_1000"].max()
                ),
                "near_optimal_candidates": len(near_optimal),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows).set_index("k"), curves