from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def file_sha256(path: str | Path) -> str:
    """Calculate a checksum without deserializing the file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: str | Path, expected: str) -> None:
    """Stop if an artifact differs from its frozen checksum."""
    if file_sha256(path) != expected:
        raise ValueError(f"Checksum mismatch: {Path(path).name}")


def check_preflight(
    project_root: str | Path,
    output_dir: str | Path,
) -> tuple[dict, dict[str, Path]]:
    """Validate the frozen decision and files before reading test data."""
    root = Path(project_root)
    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Final report directory already exists: {output_dir.name}. "
            "Inspect the existing report; do not silently repeat evaluation."
        )

    paths = {
        "decision": root / "artifacts/decision.json",
        "manifest": root / "data/processed/split_manifest.csv",
        "validation_predictions": (
            root / "artifacts/validation_predictions.csv"
        ),
        "test": root / "data/processed/test.pkl",
    }

    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    decision = json.loads(paths["decision"].read_text(encoding="utf-8"))

    required = {
        "model",
        "threshold_base",
        "k_base",
        "prediction_rule",
        "validation_metrics",
        "model_sha256",
        "manifest_sha256",
        "predictions_sha256",
    }
    missing = required - set(decision)
    if missing:
        raise ValueError(f"Missing decision fields: {sorted(missing)}")

    if decision["model"] != "logistic_regression":
        raise ValueError("Unexpected model for this frozen experiment.")

    if decision["prediction_rule"] != "score >= threshold":
        raise ValueError("Unexpected prediction rule.")

    threshold = decision["threshold_base"]
    k = decision["k_base"]

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be numeric.")
    if not np.isfinite(threshold) or not 0 <= threshold <= np.nextafter(
        1.0, np.inf
    ):
        raise ValueError("Invalid frozen threshold.")

    if isinstance(k, bool) or not isinstance(k, (int, float)):
        raise ValueError("Cost ratio must be numeric.")
    if not np.isfinite(k) or k != 5:
        raise ValueError("Expected the frozen base cost ratio of 5.")

    validation_fields = {
        "ap",
        "roc_auc",
        "brier",
        "precision",
        "recall",
        "alarms_per_1000",
        "illustrative_cost_per_1000",
        "tn",
        "fp",
        "fn",
        "tp",
    }
    if not isinstance(decision["validation_metrics"], dict):
        raise ValueError("validation_metrics must be a dictionary.")

    if not validation_fields.issubset(decision["validation_metrics"]):
        raise ValueError("Incomplete frozen validation metrics.")

    for key in validation_fields:
        value = decision["validation_metrics"][key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
        ):
            raise ValueError(f"Invalid validation metric: {key}")

    paths["model"] = (
        root / "artifacts" / f"{decision['model']}.joblib"
    )
    if not paths["model"].is_file():
        raise FileNotFoundError(paths["model"])

    for path_key, checksum_key in [
        ("model", "model_sha256"),
        ("manifest", "manifest_sha256"),
        ("validation_predictions", "predictions_sha256"),
    ]:
        checksum = decision[checksum_key]
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
        ):
            raise ValueError(f"Invalid checksum: {checksum_key}")
        verify_checksum(paths[path_key], checksum)

    return decision, paths


def run_required_tests(
    project_root: str | Path,
) -> tuple[str, pd.DataFrame]:
    """Require successful execution of all three test modules."""
    root = Path(project_root)
    expected_counts = {
        "test_baselines": 6,
        "test_threshold": 6,
        "test_evaluate": 6,
    }

    for module in expected_counts:
        path = root / "tests" / f"{module}.py"
        if not path.is_file():
            raise FileNotFoundError(
                f"Required test module missing: tests/{module}.py"
            )

    with tempfile.TemporaryDirectory() as temporary_directory:
        xml_path = Path(temporary_directory) / "pytest.xml"

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests",
                "-q",
                "--color=no",
                "-p",
                "no:cacheprovider",
                f"--junitxml={xml_path}",
            ],
            cwd=root,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )

        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise RuntimeError(f"Tests did not pass:\n{output}")

        cases = ET.parse(xml_path).getroot().findall(".//testcase")
        rows = []

        for module, minimum_count in expected_counts.items():
            matching = [
                case
                for case in cases
                if case.attrib.get("classname", "").split(".")[-1]
                == module
            ]

            if len(matching) < minimum_count:
                raise RuntimeError(
                    f"{module}: expected at least {minimum_count} "
                    f"executed tests, found {len(matching)}."
                )

            for case in matching:
                if any(
                    case.find(status) is not None
                    for status in ["failure", "error", "skipped"]
                ):
                    raise RuntimeError(
                        f"Required test did not pass: "
                        f"{module}::{case.attrib.get('name')}"
                    )

            rows.append(
                {"module": module, "passed_tests": len(matching)}
            )

    return output, pd.DataFrame(rows)


def validate_test_cohort(
    test: pd.DataFrame,
    manifest: pd.DataFrame,
    expected_rows: int = 19870,
    expected_patients: int = 14038,
    expected_positives: int = 2263,
) -> pd.Series:
    """Check test membership, patient separation, and known composition."""
    required_test = {
        "encounter_id", "patient_nbr", "target", "readmitted"
    }
    required_manifest = {"encounter_id", "patient_nbr", "split"}

    if not required_test.issubset(test.columns):
        raise ValueError("Test cohort is missing required columns.")
    if not required_manifest.issubset(manifest.columns):
        raise ValueError("Manifest is missing required columns.")

    if manifest[list(required_manifest)].isna().any().any():
        raise ValueError("Manifest contains missing identifiers or splits.")
    if test[list(required_test)].isna().any().any():
        raise ValueError("Test identifiers or outcomes contain missing values.")

    if manifest["encounter_id"].duplicated().any():
        raise ValueError("Duplicate encounter identifiers in manifest.")
    if test["encounter_id"].duplicated().any():
        raise ValueError("Duplicate encounter identifiers in test.")

    if set(manifest["split"].unique()) != {
        "train", "validation", "test"
    }:
        raise ValueError("Unexpected manifest split labels.")

    if manifest.groupby("patient_nbr")["split"].nunique().gt(1).any():
        raise ValueError("A patient belongs to multiple splits.")

    expected_pairs = (
        manifest.loc[
            manifest["split"].eq("test"),
            ["encounter_id", "patient_nbr"],
        ]
        .sort_values("encounter_id")
        .reset_index(drop=True)
    )
    actual_pairs = (
        test[["encounter_id", "patient_nbr"]]
        .sort_values("encounter_id")
        .reset_index(drop=True)
    )

    if not actual_pairs.equals(expected_pairs):
        raise ValueError("Test encounter-patient pairs do not match manifest.")

    other_patients = set(
        manifest.loc[
            ~manifest["split"].eq("test"), "patient_nbr"
        ]
    )
    if not set(test["patient_nbr"]).isdisjoint(other_patients):
        raise ValueError("Test patients overlap with development patients.")

    if not test["target"].isin([0, 1]).all():
        raise ValueError("Target must contain binary labels.")

    if not test["readmitted"].isin(["NO", ">30", "<30"]).all():
        raise ValueError("Unexpected readmission labels.")

    derived_target = test["readmitted"].eq("<30").astype(int)
    if not np.array_equal(
        test["target"].to_numpy(), derived_target.to_numpy()
    ):
        raise ValueError("Target is inconsistent with readmitted.")

    counts = (
        len(test),
        test["patient_nbr"].nunique(),
        int(test["target"].sum()),
    )
    if counts != (
        expected_rows, expected_patients, expected_positives
    ):
        raise ValueError(f"Unexpected test composition: {counts}")

    return pd.Series(
        {
            "rows": counts[0],
            "patients": counts[1],
            "positives": counts[2],
            "positive_rate": test["target"].mean(),
            "manifest_membership_verified": True,
            "patient_separation_verified": True,
        },
        name="test_checks",
    )


def positive_class_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Call predict_proba once and locate the column for label 1."""
    classes = np.asarray(model.classes_)
    if len(classes) != 2 or set(classes.tolist()) != {0, 1}:
        raise ValueError("A binary model with labels 0 and 1 is required.")

    positive_index = int(np.flatnonzero(classes == 1)[0])
    probabilities = np.asarray(model.predict_proba(X), dtype=float)

    if probabilities.shape != (len(X), 2):
        raise ValueError("Unexpected probability matrix shape.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite model probabilities.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model probabilities outside [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Probability rows do not sum to one.")

    return probabilities[:, positive_index]


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def fixed_threshold_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    k: float,
) -> tuple[dict, np.ndarray]:
    """Evaluate one fixed threshold without searching alternatives."""
    y = np.asarray(y_true)
    p = np.asarray(scores, dtype=float)

    if (
        y.ndim != 1
        or p.ndim != 1
        or len(y) != len(p)
        or len(y) == 0
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Aligned, nonempty binary labels are required.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid scores.")
    if not np.isfinite(threshold) or not 0 <= threshold <= np.nextafter(
        1.0, np.inf
    ):
        raise ValueError("Invalid threshold.")
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Invalid cost ratio.")

    y = y.astype(int)
    alerts = (p >= threshold).astype(int)
    matrix = confusion_matrix(y, alerts, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in matrix.ravel()]

    positives = int(y.sum())
    negatives = len(y) - positives
    both_classes = positives > 0 and negatives > 0

    metrics = {
        "rows": len(y),
        "positives": positives,
        "positive_rate": positives / len(y),
        "ap": (
            float(average_precision_score(y, p))
            if both_classes else np.nan
        ),
        "roc_auc": (
            float(roc_auc_score(y, p))
            if both_classes else np.nan
        ),
        "brier": float(brier_score_loss(y, p)),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "alarms": tp + fp,
        "alarms_per_1000": 1000 * (tp + fp) / len(y),
        "illustrative_cost_per_1000": (
            1000 * (fp + k * fn) / len(y)
        ),
        "none_cost_per_1000": 1000 * k * positives / len(y),
        "all_cost_per_1000": 1000 * negatives / len(y),
    }
    return metrics, matrix


def subgroup_errors(
    test: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    columns: tuple[str, ...] = ("age", "gender", "race"),
    min_rows: int = 100,
    min_class_count: int = 20,
) -> pd.DataFrame:
    """Describe subgroup errors; suppress rates for small denominators."""
    if len(test) != len(scores):
        raise ValueError("Scores must match test row order.")

    work = pd.DataFrame(
        {
            "target": test["target"].to_numpy(dtype=int),
            "alert": np.asarray(scores) >= threshold,
        }
    )
    rows = []

    for column in columns:
        if column not in test.columns:
            continue

        work["group"] = (
            test[column].astype("string").fillna("__MISSING__").to_numpy()
        )

        for group, part in work.groupby("group", sort=True):
            y = part["target"].to_numpy()
            alert = part["alert"].to_numpy()

            tp = int(((y == 1) & alert).sum())
            fp = int(((y == 0) & alert).sum())
            fn = int(((y == 1) & ~alert).sum())
            tn = int(((y == 0) & ~alert).sum())
            positives = tp + fn
            negatives = tn + fp
            alarms = tp + fp
            enough_rows = len(part) >= min_rows

            rows.append(
                {
                    "feature": column,
                    "group": str(group),
                    "rows": len(part),
                    "positives": positives,
                    "negatives": negatives,
                    "alarms": alarms,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "alert_rate": (
                        alarms / len(part) if enough_rows else np.nan
                    ),
                    "precision": (
                        safe_ratio(tp, alarms)
                        if enough_rows and alarms >= min_class_count
                        else np.nan
                    ),
                    "recall": (
                        safe_ratio(tp, positives)
                        if enough_rows and positives >= min_class_count
                        else np.nan
                    ),
                    "false_positive_rate": (
                        safe_ratio(fp, negatives)
                        if enough_rows and negatives >= min_class_count
                        else np.nan
                    ),
                    "small_group": (
                        not enough_rows
                        or min(positives, negatives) < min_class_count
                    ),
                }
            )

    return pd.DataFrame(rows)