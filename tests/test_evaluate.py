import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    file_sha256,
    fixed_threshold_metrics,
    positive_class_scores,
    subgroup_errors,
    validate_test_cohort,
    verify_checksum,
)


def example_cohort():
    test = pd.DataFrame(
        {
            "encounter_id": [3, 4],
            "patient_nbr": [30, 40],
            "readmitted": ["NO", "<30"],
            "target": [0, 1],
        }
    )
    manifest = pd.DataFrame(
        {
            "encounter_id": [1, 2, 3, 4],
            "patient_nbr": [10, 20, 30, 40],
            "split": ["train", "validation", "test", "test"],
        }
    )
    return test, manifest


def test_equal_threshold_triggers_alert():
    metrics, _ = fixed_threshold_metrics(
        np.array([0, 1]),
        np.array([0.1, 0.5]),
        threshold=0.5,
        k=5,
    )
    assert metrics["tp"] == 1
    assert metrics["fn"] == 0


def test_manual_confusion_matrix_and_cost():
    metrics, matrix = fixed_threshold_metrics(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.8, 0.4, 0.3]),
        threshold=0.4,
        k=5,
    )
    np.testing.assert_array_equal(matrix, [[1, 1], [1, 1]])
    assert metrics["illustrative_cost_per_1000"] == 1500
    assert metrics["none_cost_per_1000"] == 2500
    assert metrics["all_cost_per_1000"] == 500


def test_checksum_mismatch_stops_check(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"frozen content")
    original_checksum = file_sha256(path)

    verify_checksum(path, original_checksum)
    path.write_bytes(b"changed content")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_checksum(path, original_checksum)


def test_manifest_mismatch_and_patient_overlap_are_rejected():
    test, manifest = example_cohort()

    checks = validate_test_cohort(
        test, manifest,
        expected_rows=2,
        expected_patients=2,
        expected_positives=1,
    )
    assert checks["manifest_membership_verified"]

    bad_test = test.copy()
    bad_test.loc[0, "patient_nbr"] = 999

    with pytest.raises(ValueError, match="pairs do not match"):
        validate_test_cohort(
            bad_test, manifest,
            expected_rows=2,
            expected_patients=2,
            expected_positives=1,
        )

    overlapping_manifest = manifest.copy()
    overlapping_manifest.loc[0, "patient_nbr"] = 30

    with pytest.raises(ValueError, match="multiple splits"):
        validate_test_cohort(
            test, overlapping_manifest,
            expected_rows=2,
            expected_patients=2,
            expected_positives=1,
        )


def test_positive_column_uses_classes_and_predicts_once():
    class FakeModel:
        classes_ = np.array([1, 0])

        def __init__(self):
            self.calls = 0

        def predict_proba(self, X):
            self.calls += 1
            return np.array([[0.8, 0.2], [0.3, 0.7]])

    model = FakeModel()
    scores = positive_class_scores(model, pd.DataFrame({"x": [1, 2]}))

    np.testing.assert_allclose(scores, [0.8, 0.3])
    assert model.calls == 1


def test_small_group_rates_are_missing():
    test = pd.DataFrame(
        {
            "target": [0, 1],
            "gender": ["Example", "Example"],
        }
    )
    table = subgroup_errors(
        test,
        np.array([0.1, 0.8]),
        threshold=0.5,
    )

    assert table.loc[0, "rows"] == 2
    assert table.loc[0, "small_group"]
    assert pd.isna(table.loc[0, "precision"])
    assert pd.isna(table.loc[0, "recall"])