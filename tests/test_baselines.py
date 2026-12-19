import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src.data import get_xy, load_cohort
from src.features import FeatureTypes, NativeCategories
from src.split import assert_disjoint, make_splits


def synthetic_cohort() -> pd.DataFrame:
    patient_ids = np.repeat(np.arange(100), 2)
    target = np.tile([0, 1], 100)

    return pd.DataFrame(
        {
            "encounter_id": np.arange(200),
            "patient_nbr": patient_ids,
            "readmitted": np.where(target == 1, "<30", "NO"),
            "target": target,
            "weight": np.nan,
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 3,
            "diag_1": "250.00",
            "race": "Unknown",
        }
    )


def test_split_has_no_overlap_and_preserves_rows():
    df = synthetic_cohort()
    parts, manifest = make_splits(df)

    assert_disjoint(parts)
    assert len(manifest) == len(df)

    all_ids = pd.concat(parts.values())["encounter_id"]
    assert all_ids.is_unique
    assert set(all_ids) == set(df["encounter_id"])

    for part in parts.values():
        assert part["target"].mean() == pytest.approx(0.5)


def test_split_is_reproducible():
    df = synthetic_cohort()
    _, first = make_splits(df, random_state=42)
    _, second = make_splits(df, random_state=42)
    pd.testing.assert_frame_equal(first, second)


def test_features_exclude_outcome_and_identifiers():
    X, y = get_xy(synthetic_cohort())

    forbidden = {
        "encounter_id",
        "patient_nbr",
        "readmitted",
        "target",
        "weight",
    }
    assert forbidden.isdisjoint(X.columns)
    assert set(y.unique()) == {0, 1}


def test_loader_preserves_none_and_builds_target(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "encounter_id": [1, 2, 3],
            "patient_nbr": [10, 20, 30],
            "readmitted": ["<30", "NO", ">30"],
            "discharge_disposition_id": [1, 11, 1],
            "weight": ["?", "?", "?"],
            "payer_code": ["MC", "?", "HM"],
            "A1Cresult": ["None", "None", "Norm"],
        }
    ).to_csv(path, index=False)

    cohort = load_cohort(path)

    assert cohort["encounter_id"].tolist() == [1, 3]
    assert cohort["target"].tolist() == [1, 0]
    assert cohort.loc[0, "A1Cresult"] == "None"
    assert cohort["weight"].isna().all()


def test_native_categories_do_not_learn_validation_values():
    train = pd.DataFrame(
        {"race": ["A", "B"], "time_in_hospital": [1, 2]}
    )
    validation = pd.DataFrame(
        {"race": ["NEW"], "time_in_hospital": [3]}
    )

    schema = FeatureTypes().fit(train)
    encoder = NativeCategories().fit(schema.transform(train))

    transformed = encoder.transform(schema.transform(validation))

    assert "NEW" not in encoder.categories_["race"]
    assert pd.isna(transformed.loc[0, "race"])


def test_dummy_ap_equals_evaluation_prevalence():
    model = DummyClassifier(strategy="prior")
    model.fit(np.zeros((4, 1)), [0, 0, 0, 1])

    y_validation = np.array([0, 1, 0, 1, 0])
    scores = model.predict_proba(np.zeros((5, 1)))[:, 1]

    assert average_precision_score(
        y_validation, scores
    ) == pytest.approx(y_validation.mean())