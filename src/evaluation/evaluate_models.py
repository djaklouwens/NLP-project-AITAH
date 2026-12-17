"""
Evaluate the RQ1 comment-based and RQ2 post-based models on their shared test set.

Inputs:
    - results/tables/rq1_test_predictions.parquet
    - results/tables/rq2_test_predictions.parquet

Outputs:
    - results/tables/model_metrics_comparison.csv
    - results/tables/model_metrics_comparison.tex
    - results/figures/rq1_confusion_matrix.png
    - results/figures/rq1_confusion_matrix_normalized.png
    - results/figures/rq2_confusion_matrix.png
    - results/figures/rq2_confusion_matrix_normalized.png
    - results/figures/rq1_vs_rq2_metrics.png
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from src import config
from src.progress import ProgressReporter, get_progress

logger = logging.getLogger(__name__)

RQ1_PREDICTION_COLUMN = "rq1_pred"
RQ2_PREDICTION_COLUMN = "rq2_pred"
ID_COLUMN = "submission_id"
LABEL_COLUMN = "verdict"
LABELS = list(config.TARGET_VERDICTS)

METRICS_CSV_PATH = Path(config.TABLES_DIR) / "model_metrics_comparison.csv"
METRICS_TEX_PATH = Path(config.TABLES_DIR) / "model_metrics_comparison.tex"
METRICS_FIGURE_PATH = Path(config.FIGURES_DIR) / "rq1_vs_rq2_metrics.png"


def load_aligned_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    rq1 = pd.read_parquet(config.RQ1_PREDICTIONS_FILE)
    rq2 = pd.read_parquet(config.RQ2_PREDICTIONS_FILE)

    required_rq1 = {ID_COLUMN, LABEL_COLUMN, RQ1_PREDICTION_COLUMN}
    required_rq2 = {ID_COLUMN, LABEL_COLUMN, RQ2_PREDICTION_COLUMN}
    missing_rq1 = required_rq1.difference(rq1.columns)
    missing_rq2 = required_rq2.difference(rq2.columns)
    if missing_rq1:
        raise ValueError(f"RQ1 predictions missing columns: {sorted(missing_rq1)}")
    if missing_rq2:
        raise ValueError(f"RQ2 predictions missing columns: {sorted(missing_rq2)}")

    if rq1[ID_COLUMN].duplicated().any() or rq2[ID_COLUMN].duplicated().any():
        raise ValueError("Prediction files must contain at most one row per submission_id.")

    merged = rq1[[ID_COLUMN, LABEL_COLUMN, RQ1_PREDICTION_COLUMN]].merge(
        rq2[[ID_COLUMN, LABEL_COLUMN, RQ2_PREDICTION_COLUMN]],
        on=ID_COLUMN,
        how="outer",
        suffixes=("_rq1", "_rq2"),
        indicator=True,
        validate="one_to_one",
    )
    unmatched = merged.loc[merged["_merge"] != "both", [ID_COLUMN, "_merge"]]
    if not unmatched.empty:
        raise ValueError(
            f"RQ1/RQ2 predictions do not cover the same test submissions "
            f"({len(unmatched)} unmatched IDs)."
        )

    mismatched_labels = merged[
        merged[f"{LABEL_COLUMN}_rq1"] != merged[f"{LABEL_COLUMN}_rq2"]
    ]
    if not mismatched_labels.empty:
        raise ValueError(
            f"RQ1 and RQ2 files disagree on ground-truth verdict for "
            f"{len(mismatched_labels)} submissions."
        )

    actual = merged[f"{LABEL_COLUMN}_rq1"]
    for column in (RQ1_PREDICTION_COLUMN, RQ2_PREDICTION_COLUMN):
        invalid = set(merged[column].dropna().unique()) - set(LABELS)
        if invalid:
            raise ValueError(
                f"{column} contains labels outside {LABELS}: {sorted(invalid)}"
            )
    if actual.isna().any() or not set(actual.unique()).issubset(set(LABELS)):
        raise ValueError(f"Ground-truth verdicts must be non-null values in {LABELS}.")

    return merged, actual


def build_metrics_table(
    actual: pd.Series,
    rq1_predictions: pd.Series,
    rq2_predictions: pd.Series,
) -> pd.DataFrame:
    records = []
    for model_name, predictions in (
        ("RQ1", rq1_predictions),
        ("RQ2", rq2_predictions),
    ):
        report = classification_report(
            actual,
            predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        )
        for group, values in report.items():
            if group == "accuracy":
                records.append(
                    {"metric": "accuracy", "model": model_name, "score": values}
                )
            elif isinstance(values, dict):
                for metric_name, score in values.items():
                    records.append(
                        {
                            "metric": (
                                f"{group.replace(' ', '_')}_"
                                f"{metric_name.replace(' ', '_')}"
                            ),
                            "model": model_name,
                            "score": score,
                        }
                    )

    return (
        pd.DataFrame(records)
        .pivot(index="metric", columns="model", values="score")
        .reindex(columns=["RQ1", "RQ2"])
        .reset_index()
    )


def save_confusion_matrix(
    actual: pd.Series,
    predictions: pd.Series,
    model_name: str,
) -> None:
    matrix = confusion_matrix(actual, predictions, labels=LABELS)
    for normalize, suffix in ((None, ""), ("true", "_normalized")):
        display = ConfusionMatrixDisplay.from_predictions(
            actual,
            predictions,
            labels=LABELS,
            display_labels=LABELS,
            normalize=normalize,
            cmap="Blues",
            colorbar=False,
        )
        display.ax_.set_title(f"{model_name} confusion matrix")
        display.figure_.tight_layout()
        output_path = Path(config.FIGURES_DIR) / (
            f"{model_name.lower()}_confusion_matrix{suffix}.png"
        )
        display.figure_.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(display.figure_)

    logger.info(
        "%s confusion matrix (true labels rows, predicted labels columns):\n%s",
        model_name,
        matrix,
    )


def save_metrics_plot(metrics: pd.DataFrame) -> None:
    metric_names = [
        "accuracy",
        "macro_avg_precision",
        "macro_avg_recall",
        "macro_avg_f1-score",
    ]
    available = metrics.set_index("metric").reindex(metric_names).dropna(how="all")
    available.index = [
        "Accuracy" if name == "accuracy" else name.replace("macro_avg_", "Macro ").title()
        for name in available.index
    ]
    ax = available.plot(kind="bar", figsize=(9, 5))
    ax.set_title("RQ1 vs RQ2 classification metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Model")
    figure = ax.get_figure()
    figure.tight_layout()
    figure.savefig(METRICS_FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_metrics_latex(metrics: pd.DataFrame, output_path: Path) -> None:
    headers = [str(column) for column in metrics.columns]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\hline",
        " & ".join(headers) + r" \\",
        r"\hline",
    ]
    for row in metrics.itertuples(index=False, name=None):
        metric_name, *scores = row
        formatted_scores = [
            "" if pd.isna(score) else f"{float(score):.4f}"
            for score in scores
        ]
        lines.append(
            str(metric_name).replace("_", r"\_")
            + " & "
            + " & ".join(formatted_scores)
            + r" \\"
        )
    lines.extend((r"\hline", r"\end{tabular}"))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    force: bool = False,
    progress: ProgressReporter | None = None,
) -> pd.DataFrame:
    progress = get_progress(progress, "evaluate_models")
    progress.start(total_steps=5)

    output_paths = (
        METRICS_CSV_PATH,
        METRICS_TEX_PATH,
        METRICS_FIGURE_PATH,
        Path(config.FIGURES_DIR) / "rq1_confusion_matrix.png",
        Path(config.FIGURES_DIR) / "rq1_confusion_matrix_normalized.png",
        Path(config.FIGURES_DIR) / "rq2_confusion_matrix.png",
        Path(config.FIGURES_DIR) / "rq2_confusion_matrix_normalized.png",
    )
    if not force and all(path.exists() for path in output_paths):
        progress.skip("evaluation outputs already exist; use --force to rebuild")
        return pd.read_csv(METRICS_CSV_PATH)

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    progress.step("Load RQ1/RQ2 predictions and verify they cover the same test submissions.")
    merged, actual = load_aligned_predictions()
    rq1_predictions = merged[RQ1_PREDICTION_COLUMN]
    rq2_predictions = merged[RQ2_PREDICTION_COLUMN]

    progress.step("Calculate precision, recall, F1, and accuracy for both models.")
    metrics = build_metrics_table(actual, rq1_predictions, rq2_predictions)

    progress.step(f"Save comparison metrics as CSV and LaTeX under {config.TABLES_DIR}.")
    metrics.to_csv(METRICS_CSV_PATH, index=False)
    save_metrics_latex(metrics, METRICS_TEX_PATH)

    progress.step("Generate raw and normalized confusion matrices for both models.")
    save_confusion_matrix(actual, rq1_predictions, "rq1")
    save_confusion_matrix(actual, rq2_predictions, "rq2")

    progress.step(f"Plot the RQ1/RQ2 metrics comparison to {METRICS_FIGURE_PATH}.")
    save_metrics_plot(metrics)

    progress.detail(f"Evaluated {len(merged):,} shared test submissions.")
    progress.complete()
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
