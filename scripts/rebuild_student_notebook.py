from __future__ import annotations

import json
from pathlib import Path
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "student_performance_analysis.ipynb"


def markdown_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [
            line + "\n"
            for line in textwrap.dedent(source).strip("\n").splitlines()
        ],
    }


def code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [
            line + "\n"
            for line in textwrap.dedent(source).strip("\n").splitlines()
        ],
    }


cells = [
    markdown_cell(
        "intro",
        """
        # Student Performance Risk Classification

        Este notebook apresenta a versao profissionalizada do estudo academico original.
        O objetivo e classificar estudantes com risco de baixo desempenho final e comparar
        dois cenarios:

        - `sem_g1_g2`: previsao antecipada sem usar notas intermediarias
        - `com_g1_g2`: monitoramento durante o periodo letivo, incluindo `G1` e `G2`

        A logica de negocio foi movida para `src/` para que o notebook seja uma camada de
        comunicacao e reproducao, e nao o unico lugar onde o projeto existe.
        """
    ),
    markdown_cell(
        "setup-overview",
        """
        ## Setup do projeto

        Esta celula normaliza o caminho da workspace, registra onde os graficos serao salvos
        e prepara a importacao dos modulos reutilizaveis do repositorio.
        """
    ),
    code_cell(
        "setup-code",
        """
        from pathlib import Path
        import sys

        PROJECT_ROOT = Path.cwd().resolve()
        if PROJECT_ROOT.name == "notebooks":
            PROJECT_ROOT = PROJECT_ROOT.parent

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.append(str(PROJECT_ROOT))

        FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        PROJECT_ROOT
        """
    ),
    code_cell(
        "imports",
        """
        import pandas as pd

        from src.data_loader import load_student_data
        from src.preprocessing import TARGET_COLUMN, TARGET_DESCRIPTION, create_target
        from src.visualization import (
            plot_correlation_matrix,
            plot_g3_distribution,
            plot_target_distribution,
        )
        from src.workflow import build_scenario_comparison, run_classification_scenario
        """
    ),
    markdown_cell(
        "data-audit",
        """
        ## Carregamento e auditoria inicial

        O dataset e baixado localmente quando necessario e a variavel-alvo e criada com a
        convencao principal do projeto:

        - `target = 1`: estudante em risco (`G3 < 10`)
        - `target = 0`: estudante sem risco (`G3 >= 10`)
        """
    ),
    code_cell(
        "load-data",
        """
        df = load_student_data(subject="mat")
        df = create_target(df, threshold=10)

        dataset_summary = pd.DataFrame(
            {
                "rows": [df.shape[0]],
                "columns": [df.shape[1]],
                "risk_rate": [df[TARGET_COLUMN].mean()],
                "g3_mean": [df["G3"].mean()],
                "g3_median": [df["G3"].median()],
            }
        )

        print(TARGET_DESCRIPTION)
        display(dataset_summary.round(3))
        display(df.head())
        """
    ),
    markdown_cell(
        "eda-notes",
        """
        ## Exploracao rapida

        Em vez de manter analises dispersas pelo notebook, salvamos os graficos principais em
        `reports/figures/` para que README e documentacao possam reaproveitar os mesmos artefatos.
        """
    ),
    code_cell(
        "eda-code",
        """
        generated_figures = {
            "g3_distribution": plot_g3_distribution(df, FIGURES_DIR),
            "target_distribution": plot_target_distribution(df, TARGET_COLUMN, FIGURES_DIR),
            "correlation_matrix": plot_correlation_matrix(df, FIGURES_DIR),
        }

        missing_values = (
            df.isna()
            .sum()
            .sort_values(ascending=False)
            .rename("missing_values")
            .to_frame()
        )

        display(missing_values.head(10))
        generated_figures
        """
    ),
    markdown_cell(
        "scenario-execution",
        """
        ## Execucao dos cenarios

        Cada cenario usa o mesmo fluxo:

        1. separacao estratificada entre treino e teste
        2. preprocessamento com `ColumnTransformer`
        3. treinamento de `LogisticRegression` e `RandomForestClassifier`
        4. avaliacao priorizando `recall`
        5. geracao automatica de ROC, matrizes de confusao e importancia de variaveis
        """
    ),
    code_cell(
        "run-scenarios",
        """
        scenario_results = {
            "sem_g1_g2": run_classification_scenario(
                dataframe=df,
                scenario_name="sem_g1_g2",
                include_grade_features=False,
                output_dir=FIGURES_DIR,
            ),
            "com_g1_g2": run_classification_scenario(
                dataframe=df,
                scenario_name="com_g1_g2",
                include_grade_features=True,
                output_dir=FIGURES_DIR,
            ),
        }

        for scenario_name, artifacts in scenario_results.items():
            print(f"\\nCenario: {scenario_name}")
            display(artifacts.metrics.round(3))
        """
    ),
    code_cell(
        "scenario-comparison",
        """
        comparison_df = build_scenario_comparison(scenario_results)
        display(comparison_df.round(3))

        best_rows = comparison_df.groupby("scenario", as_index=False).first()
        display(best_rows[["scenario", "model", "recall", "f1_score", "roc_auc"]].round(3))
        """
    ),
    markdown_cell(
        "result-interpretation",
        """
        ## Leitura dos resultados

        O repositorio trata `sem_g1_g2` como cenario principal porque ele representa previsao
        antecipada. Incluir `G1` e `G2` melhora muito o desempenho, mas tambem aproxima o modelo
        de um contexto em que parte da resposta ja esta implicitamente disponivel.
        """
    ),
    code_cell(
        "interpretation-table",
        """
        interpretation = comparison_df.loc[
            :,
            ["scenario", "model", "accuracy", "precision", "recall", "f1_score", "roc_auc"],
        ].copy()
        interpretation["rank"] = interpretation.groupby("scenario")["recall"].rank(
            ascending=False,
            method="first",
        )
        display(interpretation.sort_values(["scenario", "rank"]).round(3))
        """
    ),
    markdown_cell(
        "closing",
        """
        ## Encerramento

        Este notebook ficou propositalmente enxuto:

        - `src/` concentra a logica reutilizavel
        - `tests/` valida o fluxo principal
        - `reports/figures/` recebe os artefatos gerados
        - `notebooks/original/` preserva a versao historica

        O proximo passo natural e registrar resultados em arquivos tabulares versionados para
        facilitar comparacoes entre experimentos futuros.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(
    json.dumps(notebook, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
