from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_models(
    trained_models: Dict[str, dict],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Evaluate fitted models on a held-out test split."""
    rows = []
    evaluation_details: Dict[str, dict] = {}

    for model_name, metadata in trained_models.items():
        estimator = metadata["estimator"]
        y_pred = estimator.predict(X_test)
        y_score = estimator.predict_proba(X_test)[:, 1]

        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_score),
        }
        rows.append(metrics)

        fpr, tpr, thresholds = roc_curve(y_test, y_score)
        evaluation_details[model_name] = {
            "y_pred": y_pred,
            "y_score": y_score,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=["sem_risco", "em_risco"],
                zero_division=0,
            ),
            "roc_curve": {
                "fpr": fpr,
                "tpr": tpr,
                "thresholds": thresholds,
            },
            "best_params": metadata["best_params"],
        }

    metrics_df = pd.DataFrame(rows).sort_values(
        by=["recall", "f1_score", "roc_auc"],
        ascending=False,
    )
    return metrics_df, evaluation_details

