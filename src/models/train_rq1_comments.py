"""
Train and serialize the RQ1 model predicting the AITA verdict from top-3 comments alone.

Research Question (RQ1):
    Can the 'asshole-verdict' of a submission be determined from its top 3 comments
    (with verdict acronyms removed) alone?

Purpose:
    1. Load data/processed/train_balanced.parquet and data/processed/test.parquet.
    2. Build a scikit-learn Pipeline combining TfidfVectorizer (converting cleaned comment
       text into weighted numerical n-gram features) and LogisticRegression (converting
       TF-IDF features into verdict probabilities, predicting the class with highest probability).
    3. Fit the pipeline on train_balanced['comments_clean'] with target 'verdict'.
    4. Generate predicted labels ('rq1_pred') and class probabilities ('rq1_prob_yta',
       'rq1_prob_nta') on the unseen test set.
    5. Extract the top N most predictive positive/negative TF-IDF features (by Logistic
       Regression coefficient) for interpretability.

Inputs:
    - data/processed/train_balanced.parquet
    - data/processed/test.parquet

Outputs:
    - models/rq1_comments_tfidf_logreg.joblib: Trained scikit-learn pipeline.
    - results/tables/rq1_test_predictions.parquet: Test set submission IDs, true verdicts,
      predicted verdicts, and predicted probabilities.
    - results/tables/rq1_top_features.csv: Top weighted TF-IDF terms for YTA and NTA.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config

logger = logging.getLogger(__name__)

TRAIN_PATH = Path(config.TRAIN_BALANCED_FILE)
TEST_PATH = Path(config.TEST_FILE)
MODEL_PATH = Path(config.RQ1_MODEL_FILE)
PREDICTIONS_PATH = Path(config.RQ1_PREDICTIONS_FILE)
TOP_FEATURES_PATH = Path(config.RQ1_TOP_FEATURES_FILE)

TEXT_COLUMN = "comments_clean"
LABEL_COLUMN = "verdict"
ID_COLUMN = "submission_id"


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**config.TFIDF_PARAMS)),
            ("logreg", LogisticRegression(**config.LOGREG_PARAMS)),
        ]
    )


def extract_top_features(
    pipeline: Pipeline,
    top_n: int,
) -> pd.DataFrame:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["logreg"]
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_
    classes = list(classifier.classes_)

    if coefficients.shape[0] == 1:
        yta_index = 1 if classes[0] == "NTA" else 0
        yta_coefficients = coefficients[0] if yta_index == 1 else -coefficients[0]
        nta_coefficients = -yta_coefficients
    else:
        if "YTA" not in classes or "NTA" not in classes:
            raise ValueError(f"Expected YTA and NTA classes, found {classes}")
        yta_coefficients = coefficients[classes.index("YTA")]
        nta_coefficients = coefficients[classes.index("NTA")]

    yta_top = yta_coefficients.argsort()[::-1][:top_n]
    nta_top = nta_coefficients.argsort()[::-1][:top_n]

    rows = [
        {
            "rank": rank,
            "verdict": "YTA",
            "feature": feature_names[index],
            "coefficient": float(yta_coefficients[index]),
        }
        for rank, index in enumerate(yta_top, start=1)
    ]
    rows.extend(
        {
            "rank": rank,
            "verdict": "NTA",
            "feature": feature_names[index],
            "coefficient": float(nta_coefficients[index]),
        }
        for rank, index in enumerate(nta_top, start=1)
    )
    return pd.DataFrame(rows)


def run(force: bool = False) -> pd.DataFrame:
    if (
        not force
        and MODEL_PATH.exists()
        and PREDICTIONS_PATH.exists()
        and TOP_FEATURES_PATH.exists()
    ):
        logger.info(
            "train_rq1_comments: outputs exist, skipping (use --force to rebuild)"
        )
        return pd.read_parquet(PREDICTIONS_PATH)

    train = pd.read_parquet(TRAIN_PATH)
    test = pd.read_parquet(TEST_PATH)

    for required in (TEXT_COLUMN, LABEL_COLUMN):
        if required not in train.columns:
            raise ValueError(f"Training data is missing required column: {required}")
    for required in (TEXT_COLUMN, LABEL_COLUMN):
        if required not in test.columns:
            raise ValueError(f"Test data is missing required column: {required}")
    if ID_COLUMN not in test.columns:
        raise ValueError(f"Test data is missing required column: {ID_COLUMN}")

    train_text = train[TEXT_COLUMN].fillna("").astype(str)
    test_text = test[TEXT_COLUMN].fillna("").astype(str)
    train_labels = train[LABEL_COLUMN].astype(str)
    test_labels = test[LABEL_COLUMN].astype(str)

    unexpected_train = set(train_labels.unique()) - set(config.TARGET_VERDICTS)
    if unexpected_train:
        raise ValueError(
            f"Training data contains unexpected verdict labels: {sorted(unexpected_train)}"
        )

    pipeline = build_pipeline()
    pipeline.fit(train_text, train_labels)

    predictions = pipeline.predict(test_text)
    probabilities = pipeline.predict_proba(test_text)
    classes = list(pipeline.classes_)

    output = pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN].astype(str).to_numpy(),
            "verdict": test_labels.to_numpy(),
            "rq1_pred": predictions,
        }
    )

    if "YTA" not in classes or "NTA" not in classes:
        raise ValueError(f"Model did not learn both target classes; found {classes}")

    output["rq1_prob_yta"] = probabilities[:, classes.index("YTA")]
    output["rq1_prob_nta"] = probabilities[:, classes.index("NTA")]

    top_features = extract_top_features(
        pipeline,
        top_n=int(getattr(config, "TOP_N_FEATURES", 25)),
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOP_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)
    output.to_parquet(PREDICTIONS_PATH, index=False)
    top_features.to_csv(TOP_FEATURES_PATH, index=False)

    logger.info(
        "train_rq1_comments: trained on %d rows and predicted %d test rows",
        len(train),
        len(test),
    )
    logger.info("Saved RQ1 model to %s", MODEL_PATH)
    logger.info("Saved RQ1 predictions to %s", PREDICTIONS_PATH)
    logger.info("Saved RQ1 top features to %s", TOP_FEATURES_PATH)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
