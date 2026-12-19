import numpy as np
import pandas as pd
import pytest

from src.metrics import bootstrap_ap, load_validation_predictions
from src.threshold import (
    add_costs,
    best_threshold,
    sensitivity_analysis,
    threshold_counts,
)


def test_confusion_counts_match_manual_example():
    counts = threshold_counts(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.8, 0.4, 0.3]),
    )
    row = counts.loc[np.isclose(counts["threshold"], 0.4)].iloc[0]

    assert tuple(row[["tn", "fp", "fn", "tp"]]) == (1, 1, 1, 1)


def test_trivial_strategy_costs():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.4, 0.3])
    summary, _ = sensitivity_analysis(y, scores, (5,))

    assert summary.loc[5, "none_cost_per_1000"] == 2500
    assert summary.loc[5, "all_cost_per_1000"] == 500


def test_best_threshold_matches_manual_minimum():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.4, 0.3])

    table = add_costs(threshold_counts(y, scores), k=5)
    best = best_threshold(table)

    assert best["threshold"] == pytest.approx(0.3)
    assert best["total_cost"] == 1
    assert tuple(best[["tn", "fp", "fn", "tp"]]) == (1, 1, 0, 2)


def test_tied_scores_are_not_split():
    counts = threshold_counts(
        np.array([0, 1, 0, 1]),
        np.array([0.5, 0.5, 0.5, 0.5]),
    )
    assert counts["alarms"].tolist() == [0, 4]

    # At k=1 both strategies cost 2; fewer alerts wins.
    best = best_threshold(add_costs(counts, k=1))
    assert best["alarms"] == 0


def test_cluster_bootstrap_is_reproducible():
    frame = pd.DataFrame(
        {
            "encounter_id": range(8),
            "patient_nbr": np.repeat([10, 20, 30, 40], 2),
            "target": [0, 1] * 4,
            "logistic_regression": [0.1, 0.8] * 4,
            "lightgbm": [0.3, 0.6] * 4,
        }
    )
    kwargs = {
        "score_columns": ["logistic_regression", "lightgbm"],
        "comparison": ("logistic_regression", "lightgbm"),
        "n_bootstrap": 20,
        "random_state": 42,
    }
    first_summary, first_samples = bootstrap_ap(frame, **kwargs)
    second_summary, second_samples = bootstrap_ap(frame, **kwargs)

    pd.testing.assert_frame_equal(first_summary, second_summary)
    pd.testing.assert_frame_equal(first_samples, second_samples)


def test_loader_rejects_test_encounters(tmp_path):
    predictions_path = tmp_path / "predictions.csv"
    manifest_path = tmp_path / "manifest.csv"

    pd.DataFrame(
        {
            "encounter_id": [1, 2],
            "target": [0, 1],
            "model": [0.1, 0.8],
        }
    ).to_csv(predictions_path, index=False)

    pd.DataFrame(
        {
            "encounter_id": [1, 2],
            "patient_nbr": [10, 20],
            "split": ["validation", "test"],
        }
    ).to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="exactly the validation"):
        load_validation_predictions(
            predictions_path,
            manifest_path,
            score_columns=["model"],
            expected_rows=2,
        )