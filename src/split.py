import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assert_disjoint(parts: dict[str, pd.DataFrame]) -> None:
    """Check that neither patients nor encounters overlap."""
    names = list(parts)

    for position, left in enumerate(names):
        for right in names[position + 1:]:
            left_patients = set(parts[left]["patient_nbr"])
            right_patients = set(parts[right]["patient_nbr"])
            left_encounters = set(parts[left]["encounter_id"])
            right_encounters = set(parts[right]["encounter_id"])

            assert left_patients.isdisjoint(right_patients), (
                f"Patient overlap: {left}, {right}"
            )
            assert left_encounters.isdisjoint(right_encounters), (
                f"Encounter overlap: {left}, {right}"
            )


def make_splits(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Create an approximately 60/20/20 patient-grouped split."""
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )
    fold_ids = np.full(len(df), -1, dtype=int)

    for fold_id, (_, held_out_indices) in enumerate(
        splitter.split(
            np.zeros((len(df), 1)),
            df["target"],
            groups=df["patient_nbr"],
        )
    ):
        fold_ids[held_out_indices] = fold_id

    assert (fold_ids >= 0).all()

    assignments = np.where(
        fold_ids == 0,
        "test",
        np.where(fold_ids == 1, "validation", "train"),
    )

    parts = {
        name: df.loc[assignments == name].copy()
        for name in ["train", "validation", "test"]
    }

    assert_disjoint(parts)
    assert sum(len(part) for part in parts.values()) == len(df)

    for name, part in parts.items():
        if part["target"].nunique() != 2:
            raise ValueError(f"Both outcome classes are required in {name}.")

    manifest = df[["encounter_id", "patient_nbr"]].copy()
    manifest["split"] = assignments

    return parts, manifest


def summarize_splits(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Report split composition, not model performance."""
    total_rows = sum(len(part) for part in parts.values())

    return pd.DataFrame(
        [
            {
                "split": name,
                "rows": len(part),
                "row_fraction": len(part) / total_rows,
                "patients": part["patient_nbr"].nunique(),
                "positives": int(part["target"].sum()),
                "positive_rate": part["target"].mean(),
            }
            for name, part in parts.items()
        ]
    ).set_index("split")