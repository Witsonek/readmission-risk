from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def validate_predictions(
    frame: pd.DataFrame,
    score_columns: list[str],
) -> None:
    """Validate labels, identifiers, and probability-like scores."""
    required = {
        "encounter_id",
        "patient_nbr",
        "target",
        *score_columns,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if frame.empty:
        raise ValueError("Prediction data cannot be empty.")

    if frame[["encounter_id", "patient_nbr"]].isna().any().any():
        raise ValueError("Identifiers cannot be missing.")

    if frame["encounter_id"].duplicated().any():
        raise ValueError("Encounter identifiers must be unique.")

    if frame["target"].isna().any():
        raise ValueError("Target values cannot be missing.")

    if set(frame["target"].unique()) != {0, 1}:
        raise ValueError("Both binary target classes are required.")

    scores = frame[score_columns].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be between zero and one.")


def load_validation_predictions(
    predictions_path: str | Path,
    manifest_path: str | Path,
    score_columns: list[str],
    expected_rows: int = 19870,
) -> pd.DataFrame:
    """Load predictions only if they match all validation encounters."""
    predictions = pd.read_csv(predictions_path)
    manifest = pd.read_csv(manifest_path)

    required_manifest = {"encounter_id", "patient_nbr", "split"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError("Invalid split manifest.")

    if manifest["encounter_id"].duplicated().any():
        raise ValueError("Duplicate encounter identifiers in manifest.")

    if manifest[list(required_manifest)].isna().any().any():
        raise ValueError("Missing values in split manifest.")

    if manifest.groupby("patient_nbr")["split"].nunique().gt(1).any():
        raise ValueError("A patient belongs to multiple splits.")

    required_predictions = {
        "encounter_id",
        "target",
        *score_columns,
    }
    if not required_predictions.issubset(predictions.columns):
        raise ValueError("Invalid prediction file.")

    if predictions["encounter_id"].duplicated().any():
        raise ValueError("Duplicate prediction identifiers.")

    validation_ids = set(
        manifest.loc[
            manifest["split"].eq("validation"), "encounter_id"
        ]
    )
    if set(predictions["encounter_id"]) != validation_ids:
        raise ValueError(
            "Predictions must contain exactly the validation encounters."
        )

    frame = predictions.merge(
        manifest[["encounter_id", "patient_nbr", "split"]],
        on="encounter_id",
        how="left",
        validate="one_to_one",
    )

    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} validation rows.")

    if not frame["split"].eq("validation").all():
        raise ValueError("Non-validation observations detected.")

    validate_predictions(frame, score_columns)
    return frame


def bootstrap_ap(
    frame: pd.DataFrame,
    score_columns: list[str],
    comparison: tuple[str, str],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate paired patient-cluster percentile intervals for AP."""
    validate_predictions(frame, score_columns)

    if n_bootstrap < 2:
        raise ValueError("At least two bootstrap replicates are required.")

    left, right = comparison
    if left not in score_columns or right not in score_columns:
        raise ValueError("Comparison models must be in score_columns.")

    y = frame["target"].to_numpy(dtype=int)
    group_codes, patients = pd.factorize(
        frame["patient_nbr"], sort=True
    )
    n_groups = len(patients)
    rng = np.random.default_rng(random_state)

    scores = {
        name: frame[name].to_numpy(dtype=float)
        for name in score_columns
    }

    records = []
    attempts = 0

    while len(records) < n_bootstrap:
        attempts += 1
        if attempts > n_bootstrap * 20:
            raise RuntimeError("Too many single-class bootstrap samples.")

        sampled_groups = rng.integers(
            0, n_groups, size=n_groups
        )
        multiplicities = np.bincount(
            sampled_groups, minlength=n_groups
        )
        weights = multiplicities[group_codes]
        included = weights > 0

        if np.unique(y[included]).size != 2:
            continue

        record = {
            name: average_precision_score(
                y[included],
                score[included],
                sample_weight=weights[included],
            )
            for name, score in scores.items()
        }
        record["ap_difference"] = record[left] - record[right]
        records.append(record)

    samples = pd.DataFrame(records)
    rows = []

    for name in score_columns:
        low, high = samples[name].quantile([0.025, 0.975])
        rows.append(
            {
                "metric": name,
                "estimate": average_precision_score(y, scores[name]),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )

    low, high = samples["ap_difference"].quantile([0.025, 0.975])
    rows.append(
        {
            "metric": "ap_difference",
            "estimate": (
                average_precision_score(y, scores[left])
                - average_precision_score(y, scores[right])
            ),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    )

    return pd.DataFrame(rows).set_index("metric"), samples


def select_model(ap_summary: pd.DataFrame) -> tuple[str, str]:
    """Prefer logistic regression when the difference interval spans zero."""
    difference = ap_summary.loc["ap_difference"]

    if difference["ci_low"] <= 0 <= difference["ci_high"]:
        return (
            "logistic_regression",
            "AP difference interval includes zero; prefer the simpler model.",
        )

    candidates = ["logistic_regression", "lightgbm"]
    selected = ap_summary.loc[candidates, "estimate"].idxmax()

    return (
        str(selected),
        "Choose higher validation AP; difference interval excludes zero.",
    )


def calibration_diagnostics(
    frame: pd.DataFrame,
    score_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return probabilistic scores and quantile reliability points."""
    validate_predictions(frame, score_columns)
    y = frame["target"].to_numpy(dtype=int)

    summary_rows = []
    reliability_rows = []

    for name in score_columns:
        scores = frame[name].to_numpy(dtype=float)
        observed, predicted = calibration_curve(
            y,
            scores,
            n_bins=10,
            strategy="quantile",
        )

        summary_rows.append(
            {
                "model": name,
                "ap": average_precision_score(y, scores),
                "roc_auc": roc_auc_score(y, scores),
                "brier": brier_score_loss(y, scores),
                "mean_score": float(scores.mean()),
                "observed_rate": float(y.mean()),
            }
        )

        for bin_id, (mean_score, positive_rate) in enumerate(
            zip(predicted, observed), start=1
        ):
            reliability_rows.append(
                {
                    "model": name,
                    "bin": bin_id,
                    "mean_score": float(mean_score),
                    "positive_rate": float(positive_rate),
                }
            )

    # Descriptive reference fitted to validation prevalence.
    reference = np.full(len(y), y.mean())
    summary_rows.append(
        {
            "model": "validation_prevalence_reference",
            "ap": average_precision_score(y, reference),
            "roc_auc": roc_auc_score(y, reference),
            "brier": brier_score_loss(y, reference),
            "mean_score": float(y.mean()),
            "observed_rate": float(y.mean()),
        }
    )

    return pd.DataFrame(summary_rows), pd.DataFrame(reliability_rows)