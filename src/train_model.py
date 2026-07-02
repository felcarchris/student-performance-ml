from __future__ import annotations

from typing import Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def _build_pipeline(preprocessor, model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor,
    scoring: str = "recall",
    random_state: int = 42,
) -> Dict[str, dict]:
    """Train the project models and return fitted estimators with metadata."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    logistic_pipeline = _build_pipeline(
        preprocessor=preprocessor,
        model=LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        ),
    )
    logistic_pipeline.fit(X_train, y_train)

    random_forest_pipeline = _build_pipeline(
        preprocessor=preprocessor,
        model=RandomForestClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
    )

    random_search = RandomizedSearchCV(
        estimator=random_forest_pipeline,
        param_distributions={
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 15, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
        },
        n_iter=20,
        scoring=scoring,
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )
    random_search.fit(X_train, y_train)

    return {
        "logistic_regression": {
            "estimator": logistic_pipeline,
            "best_params": {},
        },
        "random_forest": {
            "estimator": random_search.best_estimator_,
            "best_params": random_search.best_params_,
        },
    }
