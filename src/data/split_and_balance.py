"""
Perform a submission-level train/test split and balance verdict classes for model training.

Purpose:
    1. Load data/processed/preprocessed_threads.parquet.
    2. Split the dataset into train and test sets grouped by 'submission_id' using a fixed
       RANDOM_SEED and stratified by 'verdict'. Splitting at the submission level guarantees
       that RQ1 (comments) and RQ2 (post body) are trained and evaluated on the exact same
       threads, enabling valid RQ3 alignment comparison on unseen test threads.
    3. Balance the verdict classes ('YTA' vs 'NTA') on the training set (e.g., via random
       undersampling of the majority class to equalize class counts) to prevent majority-class
       bias without leaking data into the test set.
    4. Optionally support creating a balanced test set view alongside the natural test set
       if configured in src/config.py.

Inputs:
    - data/processed/preprocessed_threads.parquet

Outputs:
    - data/processed/train_balanced.parquet: Class-balanced training set.
    - data/processed/test.parquet: Unseen test set shared across RQ1, RQ2, and RQ3.
    - results/tables/split_summary.csv: Exact train/test sizes and YTA/NTA class counts.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.progress import ProgressReporter, get_progress

logger = logging.getLogger(__name__)

INPUT_PATH = Path(config.PROCESSED_DATA_DIR) / "preprocessed_threads.parquet"
TRAIN_PATH = Path(config.PROCESSED_DATA_DIR) / "train_balanced.parquet"
TEST_PATH = Path(config.PROCESSED_DATA_DIR) / "test.parquet"
TEST_BALANCED_PATH = Path(config.PROCESSED_DATA_DIR) / "test_balanced.parquet"
SUMMARY_PATH = Path(config.RESULTS_DIR) / "tables" / "split_summary.csv"

ID_COL = "submission_id"
LABEL_COL = "verdict"


def grouped_stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_submission = df.groupby(ID_COL)[LABEL_COL].agg(["first", "nunique"])
    if (per_submission["nunique"] > 1).any():
        raise ValueError("Some submission_id has more than one verdict; check extract_labels.")

    train_ids, test_ids = train_test_split(
        per_submission.index.to_numpy(),
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=per_submission["first"].to_numpy(),
    )
    train = df[df[ID_COL].isin(set(train_ids))].reset_index(drop=True)
    test = df[df[ID_COL].isin(set(test_ids))].reset_index(drop=True)

    assert set(train[ID_COL]).isdisjoint(test[ID_COL]), "train/test overlap on submission_id"
    return train, test


def undersample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    n_min = df[LABEL_COL].value_counts().min()
    balanced = pd.concat(
        [group.sample(n=n_min, random_state=seed) for _, group in df.groupby(LABEL_COL)]
    )
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def summarize(name: str, df: pd.DataFrame) -> dict:
    counts = df[LABEL_COL].value_counts()
    n = len(df)
    row = {"split": name, "n": n}
    for label in config.VERDICT_LABELS:
        row[f"n_{label}"] = int(counts.get(label, 0))
        row[f"pct_{label}"] = round(100 * counts.get(label, 0) / n, 2) if n else 0.0
    return row


def run(
    force: bool = False,
    progress: ProgressReporter | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    progress = get_progress(progress, "split_and_balance")
    progress.start(total_steps=4)

    if TRAIN_PATH.exists() and TEST_PATH.exists() and not force:
        progress.skip("split outputs already exist; use --force to rebuild")
        return pd.read_parquet(TRAIN_PATH), pd.read_parquet(TEST_PATH)

    progress.step(f"Load processed threads from {INPUT_PATH} and validate verdict labels.")
    df = pd.read_parquet(INPUT_PATH)

    n_before = len(df)
    df = df[df[LABEL_COL].isin(config.VERDICT_LABELS)].reset_index(drop=True)
    if len(df) != n_before:
        logger.warning("split_and_balance: dropped %d rows with a verdict outside %s",
                       n_before - len(df), config.VERDICT_LABELS)

    progress.detail(f"Using {len(df):,} rows with supported labels.")
    progress.step(
        "Split by submission_id and stratify by verdict so no submission appears in both sets."
    )
    train_natural, test = grouped_stratified_split(df)

    progress.step("Undersample the training split to balance verdict classes.")
    train_balanced = undersample(train_natural, seed=config.RANDOM_SEED)
    rows = [
        summarize("full", df),
        summarize("train_natural", train_natural),
        summarize("train_balanced", train_balanced),
        summarize("test", test),
    ]

    test_balanced: pd.DataFrame | None = None
    if getattr(config, "MAKE_BALANCED_TEST_VIEW", False):
        test_balanced = undersample(test, seed=config.RANDOM_SEED)
        rows.append(summarize("test_balanced", test_balanced))

    progress.step(
        f"Save train/test splits and summary under {config.PROCESSED_DATA_DIR} and "
        f"{SUMMARY_PATH}."
    )
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_balanced.to_parquet(TRAIN_PATH, index=False)
    test.to_parquet(TEST_PATH, index=False)
    if test_balanced is not None:
        test_balanced.to_parquet(TEST_BALANCED_PATH, index=False)

    summary = pd.DataFrame(rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)

    progress.detail(summary.to_string(index=False))
    progress.complete()
    return train_balanced, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
