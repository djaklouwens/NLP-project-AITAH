"""Shared DistilBERT training and prediction workflow for RQ1 and RQ2."""

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src import config
from src.progress import ProgressReporter, get_progress

logger = logging.getLogger(__name__)

LABEL_TO_ID = {"NTA": 0, "YTA": 1}
ID_TO_LABEL = {label_id: label for label, label_id in LABEL_TO_ID.items()}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def _validate_frame(
    frame: pd.DataFrame,
    required_columns: set[str],
    frame_name: str,
) -> None:
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{frame_name} is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{frame_name} contains no rows.")


def _make_dataset(
    texts: pd.Series,
    label_ids: pd.Series,
    tokenizer,
    max_length: int,
    description: str,
) -> Dataset:
    dataset = Dataset.from_dict(
        {
            "text": texts.tolist(),
            "labels": label_ids.tolist(),
        }
    )

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc=description,
    )


def run_sequence_classifier(
    *,
    text_column: str,
    prediction_column: str,
    predictions_path: Path,
    model_path: Path,
    stage_name: str,
    force: bool = False,
    progress: ProgressReporter | None = None,
) -> pd.DataFrame:
    progress = get_progress(progress, stage_name)
    progress.start(total_steps=7)

    if (
        not force
        and predictions_path.exists()
        and (model_path / "config.json").exists()
        and any(
            (model_path / weight_file).exists()
            for weight_file in ("model.safetensors", "pytorch_model.bin")
        )
    ):
        progress.skip("model and predictions already exist; use --force to retrain")
        return pd.read_parquet(predictions_path)

    progress.step("Load train/test splits and validate IDs, labels, and input text.")
    train = pd.read_parquet(config.TRAIN_BALANCED_FILE)
    test = pd.read_parquet(config.TEST_FILE)
    required_columns = {"submission_id", "verdict", text_column}
    _validate_frame(train, required_columns, "Training data")
    _validate_frame(test, required_columns, "Test data")

    if train["submission_id"].duplicated().any():
        raise ValueError("Training data contains duplicate submission_id values.")
    if test["submission_id"].duplicated().any():
        raise ValueError("Test data contains duplicate submission_id values.")

    train_labels = train["verdict"].astype(str).str.strip()
    test_labels = test["verdict"].astype(str).str.strip()
    invalid_train = set(train_labels.unique()).difference(LABEL_TO_ID)
    invalid_test = set(test_labels.unique()).difference(LABEL_TO_ID)
    if invalid_train:
        raise ValueError(f"Unexpected training verdicts: {sorted(invalid_train)}")
    if invalid_test:
        raise ValueError(f"Unexpected test verdicts: {sorted(invalid_test)}")
    if set(train_labels.unique()) != set(LABEL_TO_ID):
        raise ValueError("Training data must contain both NTA and YTA verdicts.")

    train_text = train[text_column].fillna("").astype(str)
    test_text = test[text_column].fillna("").astype(str)
    if train_text.str.strip().eq("").any() or test_text.str.strip().eq("").any():
        raise ValueError(f"{text_column} contains empty text after preprocessing.")

    params = config.DISTILBERT_PARAMS
    max_length = int(params["max_length"])
    if max_length < 2:
        raise ValueError("DISTILBERT_PARAMS['max_length'] must be at least 2.")

    seed = int(params["seed"])
    set_seed(seed)
    progress.step(
        "Select the best available device and load the pretrained tokenizer; "
        "the first run may download model files."
    )
    device = select_device()
    logger.info("%s: selected device %s", stage_name, device)
    progress.detail(f"Selected device: {device}.")

    model_name = str(params["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    progress.step("Tokenize the training text; runtime depends on dataset size and CPU/GPU.")
    train_dataset = _make_dataset(
        train_text,
        train_labels.map(LABEL_TO_ID),
        tokenizer,
        max_length,
        "Tokenizing training text",
    )

    progress.step("Tokenize held-out test text for prediction.")
    test_dataset = _make_dataset(
        test_text,
        test_labels.map(LABEL_TO_ID),
        tokenizer,
        max_length,
        "Tokenizing test text",
    )

    progress.step("Load pretrained sequence-classification weights and configure padding.")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    progress.step(
        f"Fine-tune DistilBERT for {params['epochs']} epoch(s) on {device}; "
        "training time depends on dataset size, batch size, and available hardware."
    )
    with TemporaryDirectory(prefix=f"{stage_name}_trainer_") as output_dir:
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=float(params["epochs"]),
            per_device_train_batch_size=int(params["train_batch_size"]),
            per_device_eval_batch_size=int(params["eval_batch_size"]),
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            seed=seed,
            data_seed=seed,
            use_cpu=device.type == "cpu",
            save_strategy="no",
            logging_strategy="epoch",
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )
        trainer.train()

        progress.step("Predict the test split and save the trained model and tokenizer.")
        prediction_output = trainer.predict(test_dataset)
        model_path.mkdir(parents=True, exist_ok=True)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)

    logits = prediction_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] != len(LABEL_TO_ID):
        raise ValueError(f"Expected two-class logits, received shape {logits.shape}.")

    shifted_logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    predicted_ids = probabilities.argmax(axis=1)

    predictions = pd.DataFrame(
        {
            "submission_id": test["submission_id"].astype(str).to_numpy(),
            "verdict": test_labels.to_numpy(),
            prediction_column: [ID_TO_LABEL[int(label_id)] for label_id in predicted_ids],
            f"{prediction_column.replace('_pred', '')}_prob_yta": probabilities[:, 1],
            f"{prediction_column.replace('_pred', '')}_prob_nta": probabilities[:, 0],
        }
    )
    predictions.to_parquet(predictions_path, index=False)

    logger.info(
        "%s: trained on %d rows and predicted %d test rows",
        stage_name,
        len(train),
        len(test),
    )
    logger.info("Saved model and tokenizer to %s", model_path)
    logger.info("Saved predictions to %s", predictions_path)
    progress.complete()
    return predictions
