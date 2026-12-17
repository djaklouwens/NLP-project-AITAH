"""
Train and serialize the RQ2 model predicting the AITA verdict from the post body alone.

Research Question (RQ2):
    Can the 'asshole-verdict' of a submission be determined from its post body alone?

Purpose:
    1. Load data/processed/train_balanced.parquet and data/processed/test.parquet.
    2. Build a scikit-learn Pipeline combining TfidfVectorizer and LogisticRegression
       matching the RQ1 architecture for a fair comparison.
    3. Fit the pipeline on train_balanced['post_clean'] (original story body without
       comments) with target 'verdict'.
    4. Generate predicted labels ('rq2_pred') and class probabilities ('rq2_prob_yta',
       'rq2_prob_nta') on the exact same unseen test set used in RQ1.
    5. Extract the top N most predictive TF-IDF features (by Logistic Regression coefficient)
       to analyze which narrative cues drive post-based predictions.

Inputs:
    - data/processed/train_balanced.parquet
    - data/processed/test.parquet

Outputs:
    - models/rq2_posts_tfidf_logreg.joblib: Trained scikit-learn pipeline.
    - results/tables/rq2_test_predictions.parquet: Test set submission IDs, true verdicts,
      predicted verdicts, and predicted probabilities.
    - results/tables/rq2_top_features.csv: Top weighted TF-IDF terms for YTA and NTA.
"""


import pandas as pd
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score


# 0. Check GPU

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:",
          round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
          "GB")
else:
    print("WARNING: GPU not available. Running on CPU.")


# 1. Prepare data

df = filtered_submissions_df.copy()

df["selftext"] = df["selftext"].fillna("").astype(str)

# Map verdicts to binary labels
label_mapping = {
    "Asshole": 1,
    "YTA": 1,
    "Not the A-hole": 0,
    "Not the Asshole": 0,
    "NTA": 0
}

# Keep only YTA and NTA submissions
df["label"] = df["link_flair_text"].map(label_mapping)

df = df.dropna(subset=["label"])

# Balance dataset using undersampling

df_yta = df[df["label"] == 1]
df_nta = df[df["label"] == 0]

# Randomly select the same number of NTA samples as YTA
df_nta_balanced = df_nta.sample(
    n=len(df_yta),
    random_state=42
)

# Combine both classes
df_balanced = pd.concat(
    [df_yta, df_nta_balanced]
)

# Shuffle dataset
df_balanced = df_balanced.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

df = df_balanced

print(df["label"].value_counts())

X = df["selftext"].tolist()
y = df["label"].astype(int).tolist()

print("\nNumber of submissions:", len(X))
print("YTA:", sum(y))
print("NTA:", len(y) - sum(y))


# 2. Split into training, validation and test sets

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))


# 3. Load RoBERTa tokenizer

model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"

tokenizer = AutoTokenizer.from_pretrained(model_name)


# 4. Create PyTorch Dataset

class RedditDataset(Dataset):

    def __init__(self, texts, labels=None):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=512
        )

        item = {
            key: torch.tensor(value)
            for key, value in encoding.items()
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(
                self.labels[idx],
                dtype=torch.long
            )

        return item


train_dataset = RedditDataset(X_train, y_train)
val_dataset = RedditDataset(X_val, y_val)
test_dataset = RedditDataset(X_test, y_test)


# Dynamically pad sequences within each batch

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# 5. Load RoBERTa classification model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    ignore_mismatched_sizes=True,
    id2label={0: "NTA", 1: "YTA"},
    label2id={"NTA": 0, "YTA": 1}
)

# 6. Define evaluation metrics

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions)
    }


# 7. Training parameters (GPU)

training_args = TrainingArguments(

    output_dir="./bert_results",

    num_train_epochs=3,

    # Batch sizes
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    # Optimizer
    learning_rate=2e-5,
    weight_decay=0.01,

    # Evaluation and saving
    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",

    # GPU acceleration
    fp16=torch.cuda.is_available(),
    dataloader_pin_memory=torch.cuda.is_available(),

    # Logging
    logging_steps=100,
    report_to="none"
)


# 8. Train BERT

trainer = Trainer(

    model=model,
    args=training_args,

    train_dataset=train_dataset,
    eval_dataset=val_dataset,

    data_collator=data_collator,
    compute_metrics=compute_metrics

)

print("\nStarting BERT training...")

trainer.train()


# 9. Evaluate on the test set

predictions = trainer.predict(test_dataset)

predicted_labels = np.argmax(
    predictions.predictions,
    axis=1
)

print("\nTest set performance:")

print(classification_report(
    y_test,
    predicted_labels,
    labels=[0, 1],
    target_names=["NTA", "YTA"]
))


# 10. Store predictions

results = pd.DataFrame({

    "selftext": X_test,

    "actual_verdict": [
        "NTA" if y == 0 else "YTA"
        for y in y_test
    ],

    "predicted_verdict": [
        "NTA" if y == 0 else "YTA"
        for y in predicted_labels
    ]

})

print(results.head())


# 11. Save results

results.to_csv(
    "bert_predictions.csv",
    index=False
)


# 12. Save trained model and tokenizer

trainer.save_model("./bert_final_model")

tokenizer.save_pretrained("./bert_final_model")

print("\nTraining completed!")
print("Predictions saved to bert_predictions.csv")
print("Model saved to bert_final_model")
