"""
Fine-tune a DistilBERT classifier to predict verdicts from submission post bodies.

The model is trained on ``post_clean`` from the balanced training split and
evaluated on the shared, held-out test split. Labels map to NTA=0 and YTA=1.

Outputs:
    - models/rq2_posts_distilbert/: Saved DistilBERT model and tokenizer.
    - results/tables/rq2_test_predictions.parquet: IDs, true labels, predictions,
      and predicted NTA/YTA probabilities.
"""

from __future__ import annotations

import logging
import sys

import pandas as pd

from src import config
from src.progress import ProgressReporter
from src.models.transformer_training import run_sequence_classifier


def run(
    force: bool = False,
    progress: ProgressReporter | None = None,
) -> pd.DataFrame:
    return run_sequence_classifier(
        text_column="post_clean",
        prediction_column="rq2_pred",
        predictions_path=config.RQ2_PREDICTIONS_FILE,
        model_path=config.RQ2_MODEL_FILE,
        stage_name="train_rq2_posts",
        force=force,
        progress=progress,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
