from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.model_selection import train_test_split

from src.evaluate_model import evaluate_models
from src.preprocessing import build_preprocessor, split_features_target
from src.train_model import train_models
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curves,
)


@dataclass
class ScenarioArtifacts:
    metrics: pd.DataFrame
    evaluation_details: Dict[str, dict]
    trained_models: Dict[str, dict]
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]


def run_classification_scenario(
    dataframe: pd.DataFrame,
    scenario_name: str,
    include_grade_features: bool,
    output_dir: Path,
    scoring: str = "recall",
    random_state: int = 42,
    test_size: float = 0.2,
) -> ScenarioArtifacts:
    """Train and evaluate the configured scenario end to end."""
    X, y = split_features_target(
        dataframe,
        include_grade_features=include_grade_features,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    trained_models = train_models(
        X_train,
        y_train,
        preprocessor,
        scoring=scoring,
        random_state=random_state,
    )
    metrics_df, evaluation_details = evaluate_models(
        trained_models,
        X_test,
        y_test,
    )

    plot_roc_curves(evaluation_details, scenario_name, output_dir)

    for model_name, details in evaluation_details.items():
        plot_confusion_matrix(
            details["confusion_matrix"],
            model_name,
            scenario_name,
            output_dir,
        )

    random_forest_pipeline = trained_models["random_forest"]["estimator"]
    plot_feature_importance(random_forest_pipeline, scenario_name, output_dir)

    return ScenarioArtifacts(
        metrics=metrics_df,
        evaluation_details=evaluation_details,
        trained_models=trained_models,
        train_shape=X_train.shape,
        test_shape=X_test.shape,
    )


def build_scenario_comparison(scenario_results: Dict[str, ScenarioArtifacts]) -> pd.DataFrame:
    """Combine scenario metrics into a single comparison table."""
    return pd.concat(
        [
            artifacts.metrics.assign(
                scenario=scenario_name,
                train_rows=artifacts.train_shape[0],
                test_rows=artifacts.test_shape[0],
            )
            for scenario_name, artifacts in scenario_results.items()
        ],
        ignore_index=True,
    ).sort_values(
        by=["scenario", "recall", "f1_score", "roc_auc"],
        ascending=[True, False, False, False],
    )
