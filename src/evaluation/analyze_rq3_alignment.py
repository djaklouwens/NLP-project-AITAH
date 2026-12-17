"""
Analyze alignment and disagreement between comment-based (RQ1) and post-based (RQ2)
verdict predictions on the shared unseen test set.

Inputs:
    - RQ1 and RQ2 test predictions from src/config.py
    - data/processed/test.parquet
    - RQ1 and RQ2 trained pipelines from src/config.py

Outputs:
    - results/tables/rq3_alignment_metrics.csv
    - results/figures/rq3_alignment_heatmap.png
    - results/figures/rq3_probability_scatter.png
    - results/error_analysis/rq3_disagreement_cases.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config

logger = logging.getLogger(__name__)

ID_COLUMN = "submission_id"
LABEL_COLUMN = "verdict"
RQ1_PREDICTION_COLUMN = "rq1_pred"
RQ2_PREDICTION_COLUMN = "rq2_pred"
RQ1_PROBABILITY_COLUMN = "rq1_prob_yta"
RQ2_PROBABILITY_COLUMN = "rq2_prob_yta"
LABELS = list(config.TARGET_VERDICTS)

METRICS_PATH = Path(config.TABLES_DIR) / "rq3_alignment_metrics.csv"
HEATMAP_PATH = Path(config.FIGURES_DIR) / "rq3_alignment_heatmap.png"
SCATTER_PATH = Path(config.FIGURES_DIR) / "rq3_probability_scatter.png"
DISAGREEMENTS_PATH = (
    Path(config.ERROR_ANALYSIS_DIR) / "rq3_disagreement_cases.csv"
)


def load_aligned_data() -> pd.DataFrame:
    rq1 = pd.read_parquet(config.RQ1_PREDICTIONS_FILE)
    rq2 = pd.read_parquet(config.RQ2_PREDICTIONS_FILE)
    test = pd.read_parquet(config.TEST_FILE)

    required_rq1 = {
        ID_COLUMN,
        LABEL_COLUMN,
        RQ1_PREDICTION_COLUMN,
        RQ1_PROBABILITY_COLUMN,
    }
    required_rq2 = {
        ID_COLUMN,
        LABEL_COLUMN,
        RQ2_PREDICTION_COLUMN,
        RQ2_PROBABILITY_COLUMN,
    }
    required_test = {ID_COLUMN, LABEL_COLUMN, "post_clean", "comments_clean"}
    for frame_name, frame, required in (
        ("RQ1 predictions", rq1, required_rq1),
        ("RQ2 predictions", rq2, required_rq2),
        ("test data", test, required_test),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{frame_name} missing columns: {sorted(missing)}")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{frame_name} contains duplicate {ID_COLUMN} values.")

    rq1 = rq1[
        [ID_COLUMN, LABEL_COLUMN, RQ1_PREDICTION_COLUMN, RQ1_PROBABILITY_COLUMN]
    ].rename(columns={LABEL_COLUMN: "verdict_rq1"})
    rq2 = rq2[
        [ID_COLUMN, LABEL_COLUMN, RQ2_PREDICTION_COLUMN, RQ2_PROBABILITY_COLUMN]
    ].rename(columns={LABEL_COLUMN: "verdict_rq2"})
    merged = rq1.merge(
        rq2,
        on=ID_COLUMN,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    unmatched = merged.loc[merged["_merge"] != "both", ID_COLUMN]
    if not unmatched.empty:
        raise ValueError(
            f"RQ1 and RQ2 predictions have {len(unmatched)} unmatched submissions."
        )
    if (merged["verdict_rq1"] != merged["verdict_rq2"]).any():
        raise ValueError("RQ1 and RQ2 prediction files disagree on ground-truth verdicts.")

    metadata_columns = [
        column
        for column in (
            ID_COLUMN,
            "score",
            "upvote_ratio",
            "controversiality",
            "post_clean",
            "comments_clean",
        )
        if column in test.columns
    ]
    test_metadata = test[metadata_columns + [LABEL_COLUMN]].rename(
        columns={LABEL_COLUMN: "verdict_test"}
    )
    merged = merged.merge(
        test_metadata,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if merged["verdict_test"].isna().any():
        raise ValueError("Some prediction submissions are missing from the test split.")
    if (merged["verdict_test"] != merged["verdict_rq1"]).any():
        raise ValueError("Prediction ground-truth labels disagree with the test split.")

    for column in (
        RQ1_PREDICTION_COLUMN,
        RQ2_PREDICTION_COLUMN,
        "verdict_test",
    ):
        invalid = set(merged[column].dropna().unique()) - set(LABELS)
        if invalid:
            raise ValueError(f"{column} contains labels outside {LABELS}: {sorted(invalid)}")

    return merged.rename(columns={"verdict_test": LABEL_COLUMN}).drop(
        columns=["verdict_rq1", "verdict_rq2", "_merge"]
    )


def alignment_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    agree = merged[RQ1_PREDICTION_COLUMN] == merged[RQ2_PREDICTION_COLUMN]
    disagree = ~agree
    actual = merged[LABEL_COLUMN]
    rq1_predictions = merged[RQ1_PREDICTION_COLUMN]
    rq2_predictions = merged[RQ2_PREDICTION_COLUMN]

    records = [
        ("submission_count", len(merged)),
        ("agreement_rate", float(agree.mean())),
        (
            "cohen_kappa",
            float(cohen_kappa_score(rq1_predictions, rq2_predictions, labels=LABELS)),
        ),
        (
            "yta_probability_pearson",
            float(merged[RQ1_PROBABILITY_COLUMN].corr(merged[RQ2_PROBABILITY_COLUMN])),
        ),
        (
            "yta_probability_spearman",
            float(
                merged[RQ1_PROBABILITY_COLUMN].corr(
                    merged[RQ2_PROBABILITY_COLUMN], method="spearman"
                )
            ),
        ),
        ("agreement_count", int(agree.sum())),
        ("disagreement_count", int(disagree.sum())),
    ]

    if agree.any():
        records.append(
            (
                "accuracy_when_models_agree",
                float((rq1_predictions[agree] == actual[agree]).mean()),
            )
        )
    if disagree.any():
        records.extend(
            [
                (
                    "rq1_accuracy_when_models_disagree",
                    float((rq1_predictions[disagree] == actual[disagree]).mean()),
                ),
                (
                    "rq2_accuracy_when_models_disagree",
                    float((rq2_predictions[disagree] == actual[disagree]).mean()),
                ),
            ]
        )

    disagreement_indicator = disagree.astype(float)
    for column in ("controversiality", "upvote_ratio"):
        if column in merged.columns:
            numeric_values = pd.to_numeric(merged[column], errors="coerce")
            records.append(
                (
                    f"disagreement_{column}_pearson",
                    float(disagreement_indicator.corr(numeric_values)),
                )
            )

    return pd.DataFrame(records, columns=["metric", "value"])


def save_alignment_heatmap(merged: pd.DataFrame) -> None:
    matrix = pd.crosstab(
        merged[RQ1_PREDICTION_COLUMN],
        merged[RQ2_PREDICTION_COLUMN],
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix.to_numpy(), cmap="Blues")
    axis.set_xticks(range(len(LABELS)), labels=LABELS)
    axis.set_yticks(range(len(LABELS)), labels=LABELS)
    axis.set_xlabel("RQ2 prediction")
    axis.set_ylabel("RQ1 prediction")
    axis.set_title("RQ1 vs RQ2 prediction alignment")
    threshold = matrix.to_numpy().max() / 2 if matrix.size else 0
    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            count = int(matrix.iloc[row, column])
            axis.text(
                column,
                row,
                str(count),
                ha="center",
                va="center",
                color="white" if count > threshold else "black",
            )
    figure.colorbar(image, ax=axis, label="Submission count")
    figure.tight_layout()
    figure.savefig(HEATMAP_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_probability_scatter(merged: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(
        merged[RQ1_PROBABILITY_COLUMN],
        merged[RQ2_PROBABILITY_COLUMN],
        alpha=0.4,
        s=12,
    )
    axis.set_xlabel("RQ1 predicted YTA probability")
    axis.set_ylabel("RQ2 predicted YTA probability")
    axis.set_title("RQ1 vs RQ2 predicted probabilities")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(SCATTER_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


def top_contributions(
    pipeline,
    texts: pd.Series,
    predictions: pd.Series,
    top_n: int = 5,
) -> list[str]:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["logreg"]
    classes = list(classifier.classes_)
    if "YTA" not in classes or "NTA" not in classes:
        raise ValueError(f"Expected YTA and NTA model classes, found {classes}")

    coefficients = classifier.coef_[0]
    if classes[1] == "NTA":
        coefficients = -coefficients

    matrix = vectorizer.transform(texts.fillna("").astype(str))
    feature_names = vectorizer.get_feature_names_out()
    results = []
    for row_index, prediction in enumerate(predictions):
        row = matrix.getrow(row_index)
        contributions = row.data * coefficients[row.indices]
        order = np.argsort(contributions)
        if prediction == "YTA":
            order = order[::-1]
        selected = order[:top_n]
        results.append(
            ", ".join(
                f"{feature_names[row.indices[index]]} ({contributions[index]:+.4f})"
                for index in selected
            )
        )
    return results


def disagreement_cases(merged: pd.DataFrame) -> pd.DataFrame:
    disagreements = merged.loc[
        merged[RQ1_PREDICTION_COLUMN] != merged[RQ2_PREDICTION_COLUMN]
    ].copy()
    disagreements["rq1_top_comment_features"] = ""
    disagreements["rq2_top_post_features"] = ""
    if disagreements.empty:
        return disagreements

    rq1_model = joblib.load(config.RQ1_MODEL_FILE)
    rq2_model = joblib.load(config.RQ2_MODEL_FILE)
    disagreements["rq1_top_comment_features"] = top_contributions(
        rq1_model,
        disagreements["comments_clean"],
        disagreements[RQ1_PREDICTION_COLUMN],
    )
    disagreements["rq2_top_post_features"] = top_contributions(
        rq2_model,
        disagreements["post_clean"],
        disagreements[RQ2_PREDICTION_COLUMN],
    )
    return disagreements


def run(force: bool = False) -> pd.DataFrame:
    output_paths = (
        METRICS_PATH,
        HEATMAP_PATH,
        SCATTER_PATH,
        DISAGREEMENTS_PATH,
    )
    if not force and all(path.exists() for path in output_paths):
        logger.info(
            "analyze_rq3_alignment: outputs exist, skipping (use --force to rebuild)"
        )
        return pd.read_csv(METRICS_PATH)

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.ERROR_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    merged = load_aligned_data()
    metrics = alignment_metrics(merged)
    disagreements = disagreement_cases(merged)

    metrics.to_csv(METRICS_PATH, index=False)
    disagreements.to_csv(DISAGREEMENTS_PATH, index=False)
    save_alignment_heatmap(merged)
    save_probability_scatter(merged)

    logger.info(
        "Analyzed alignment for %d submissions; %d predictions disagree",
        len(merged),
        len(disagreements),
    )
    logger.info("Saved RQ3 metrics to %s", METRICS_PATH)
    logger.info("Saved RQ3 disagreement cases to %s", DISAGREEMENTS_PATH)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
