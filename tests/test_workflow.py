from pathlib import Path

from src.data_loader import load_student_data
from src.preprocessing import TARGET_COLUMN, create_target
from src.workflow import build_scenario_comparison, run_classification_scenario


def test_run_classification_scenario_generates_ranked_metrics(tmp_path: Path) -> None:
    dataframe = create_target(load_student_data(subject="mat"))

    artifacts = run_classification_scenario(
        dataframe=dataframe,
        scenario_name="sem_g1_g2",
        include_grade_features=False,
        output_dir=tmp_path,
    )

    assert list(artifacts.metrics.columns) == [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]
    assert artifacts.metrics.iloc[0]["recall"] >= artifacts.metrics.iloc[-1]["recall"]
    assert "logistic_regression" in artifacts.evaluation_details
    assert "random_forest" in artifacts.trained_models
    assert (tmp_path / "sem_g1_g2_roc_curve.png").exists()


def test_build_scenario_comparison_adds_split_metadata(tmp_path: Path) -> None:
    dataframe = create_target(load_student_data(subject="mat"))

    primary = run_classification_scenario(
        dataframe=dataframe,
        scenario_name="sem_g1_g2",
        include_grade_features=False,
        output_dir=tmp_path,
    )
    monitoring = run_classification_scenario(
        dataframe=dataframe,
        scenario_name="com_g1_g2",
        include_grade_features=True,
        output_dir=tmp_path,
    )

    comparison = build_scenario_comparison(
        {
            "sem_g1_g2": primary,
            "com_g1_g2": monitoring,
        }
    )

    assert TARGET_COLUMN not in comparison.columns
    assert {"scenario", "train_rows", "test_rows"}.issubset(comparison.columns)
    assert set(comparison["scenario"]) == {"sem_g1_g2", "com_g1_g2"}
