from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "target"
TARGET_DESCRIPTION = "1 = aluno em risco (G3 < 10), 0 = aluno sem risco (G3 >= 10)"


def create_target(
    df: pd.DataFrame,
    threshold: int = 10,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Create a binary target where 1 indicates low final performance."""
    prepared_df = df.copy()
    prepared_df[target_column] = (prepared_df["G3"] < threshold).astype(int)
    return prepared_df


def split_features_target(
    df: pd.DataFrame,
    include_grade_features: bool = False,
    target_column: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split the dataframe into predictors and target for a chosen scenario."""
    columns_to_drop = ["G3", target_column]
    if not include_grade_features:
        columns_to_drop.extend(["G1", "G2"])

    X = df.drop(columns=columns_to_drop)
    y = df[target_column]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a preprocessing pipeline for numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

