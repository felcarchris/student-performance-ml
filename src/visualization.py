from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_g3_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["G3"], kde=True, bins=20, color="#2b6cb0", ax=ax)
    ax.set_title("Distribuicao da Nota Final (G3)")
    ax.set_xlabel("Nota final")
    ax.set_ylabel("Frequencia")
    return _save_figure(fig, output_dir / "g3_distribution.png")


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str,
    output_dir: Path,
) -> Path:
    label_map = {0: "Sem risco", 1: "Em risco"}
    counts = df[target_column].map(label_map).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=["#2f855a", "#c53030"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Distribuicao da Variavel-Alvo")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Quantidade de estudantes")
    return _save_figure(fig, output_dir / "target_distribution.png")


def plot_correlation_matrix(df: pd.DataFrame, output_dir: Path) -> Path:
    numeric_df = df.select_dtypes(include=["number"])

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0,
        annot=False,
        ax=ax,
    )
    ax.set_title("Matriz de Correlacao das Variaveis Numericas")
    return _save_figure(fig, output_dir / "correlation_matrix.png")


def plot_confusion_matrix(
    confusion_matrix_values,
    model_name: str,
    scenario_name: str,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix_values,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Sem risco", "Em risco"],
        yticklabels=["Sem risco", "Em risco"],
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusao - {model_name}")
    ax.set_xlabel("Predicao")
    ax.set_ylabel("Valor real")
    filename = f"{scenario_name}_{model_name}_confusion_matrix.png"
    return _save_figure(fig, output_dir / filename)


def plot_roc_curves(
    evaluation_details: dict,
    scenario_name: str,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, details in evaluation_details.items():
        fpr = details["roc_curve"]["fpr"]
        tpr = details["roc_curve"]["tpr"]
        ax.plot(fpr, tpr, linewidth=2, label=model_name)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Curvas ROC")
    ax.set_xlabel("Taxa de falso positivo")
    ax.set_ylabel("Taxa de verdadeiro positivo")
    ax.legend()
    return _save_figure(fig, output_dir / f"{scenario_name}_roc_curve.png")


def plot_feature_importance(
    fitted_pipeline,
    scenario_name: str,
    output_dir: Path,
    top_n: int = 15,
) -> Path:
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        color="#2b6cb0",
        ax=ax,
    )
    ax.set_title("Importancia das Variaveis - Random Forest")
    ax.set_xlabel("Importancia")
    ax.set_ylabel("Variavel")
    return _save_figure(fig, output_dir / f"{scenario_name}_random_forest_feature_importance.png")
