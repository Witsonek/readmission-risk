from pathlib import Path

import pandas as pd


def load_cohort(path: str | Path) -> pd.DataFrame:
    """Load encounters and apply the predefined cohort definition."""
    df = pd.read_csv(
        path,
        na_values=["?"],
        keep_default_na=False,
        dtype={"payer_code": "string"},
        low_memory=False,
    )

    required = {
        "encounter_id",
        "patient_nbr",
        "readmitted",
        "discharge_disposition_id",
        "weight",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df["readmitted"].isna().any():
        raise ValueError("The outcome contains missing values.")

    unexpected = set(df["readmitted"].unique()) - {"NO", ">30", "<30"}
    if unexpected:
        raise ValueError(f"Unexpected outcome values: {unexpected}")

    if df["encounter_id"].duplicated().any():
        raise ValueError("Encounter identifiers must be unique.")

    if df[["encounter_id", "patient_nbr"]].isna().any().any():
        raise ValueError("Encounter and patient identifiers cannot be missing.")

    excluded_discharge_ids = [11, 13, 14, 19, 20, 21]

    # Exclude deaths and hospice discharges by project scope.
    df = df.loc[
        ~df["discharge_disposition_id"].isin(excluded_discharge_ids)
    ].copy()

    df["target"] = df["readmitted"].eq("<30").astype("int8")
    return df.reset_index(drop=True)


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the outcome and identifiers."""
    excluded = [
        "encounter_id",
        "patient_nbr",
        "readmitted",
        "target",
        "weight",
    ]
    X = df.drop(columns=excluded).copy()
    y = df["target"].astype(int).copy()
    return X, y