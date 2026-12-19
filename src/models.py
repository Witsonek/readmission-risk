from time import perf_counter

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.features import (
    FeatureTypes,
    NativeCategories,
    make_linear_preprocessor,
)


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create independent, unfitted baseline pipelines."""
    return {
        "dummy": Pipeline(
            [
                ("schema", FeatureTypes()),
                (
                    "classifier",
                    DummyClassifier(
                        strategy="prior",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("schema", FeatureTypes()),
                ("preprocessor", make_linear_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=2000,
                        class_weight=None,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("schema", FeatureTypes()),
                ("categories", NativeCategories()),
                (
                    "classifier",
                    LGBMClassifier(
                        objective="binary",
                        n_estimators=100,
                        learning_rate=0.1,
                        num_leaves=31,
                        class_weight=None,
                        random_state=random_state,
                        n_jobs=2,
                        verbosity=-1,
                        deterministic=True,
                        force_col_wise=True,
                    ),
                ),
            ]
        ),
    }


def fit_and_validate(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on training data and evaluate on validation data only."""
    rows = []
    predictions = pd.DataFrame(
        {"target": y_validation.to_numpy()},
        index=X_validation.index,
    )

    for name, model in models.items():
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

        scores = model.predict_proba(X_validation)[:, 1]
        predictions[name] = scores

        rows.append(
            {
                "model": name,
                "validation_ap": average_precision_score(
                    y_validation, scores
                ),
                "validation_roc_auc": roc_auc_score(
                    y_validation, scores
                ),
                "fit_seconds": fit_seconds,
            }
        )

    results = pd.DataFrame(rows).sort_values(
        "validation_ap", ascending=False
    )
    return results.reset_index(drop=True), predictions