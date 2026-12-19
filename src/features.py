import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


class FeatureTypes(BaseEstimator, TransformerMixin):
    """Learn a feature schema and normalize categorical values."""

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
    ) -> "FeatureTypes":
        self.columns_ = X.columns.tolist()
        categorical_codes = {
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
            "diag_1",
            "diag_2",
            "diag_3",
        }

        self.categorical_columns_ = [
            column
            for column in self.columns_
            if column in categorical_codes
            or not pd.api.types.is_numeric_dtype(X[column])
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        output = X.loc[:, self.columns_].copy()

        for column in self.categorical_columns_:
            output[column] = (
                output[column]
                .astype("string")
                .fillna("__MISSING__")
                .astype(object)
            )

        numeric_columns = [
            column
            for column in self.columns_
            if column not in self.categorical_columns_
        ]
        for column in numeric_columns:
            output[column] = pd.to_numeric(
                output[column], errors="raise"
            ).astype(float)

        return output


class NativeCategories(BaseEstimator, TransformerMixin):
    """Learn pandas category vocabularies from training data."""

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
    ) -> "NativeCategories":
        self.categories_ = {
            column: pd.unique(X[column]).tolist()
            for column in X.columns
            if not pd.api.types.is_numeric_dtype(X[column])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "categories_")
        output = X.copy()

        for column, categories in self.categories_.items():
            known = output[column].where(output[column].isin(categories))
            output[column] = pd.Categorical(
                known,
                categories=categories,
                ordered=False,
            )

        return output


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [
        column
        for column in X.columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [
        column
        for column in X.columns
        if not pd.api.types.is_numeric_dtype(X[column])
    ]


def make_linear_preprocessor() -> ColumnTransformer:
    """Build training-fitted numeric and categorical preprocessing."""
    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=20,
        sparse_output=True,
        dtype=np.float64,
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", encoder, categorical_columns),
        ],
        sparse_threshold=1.0,
    )