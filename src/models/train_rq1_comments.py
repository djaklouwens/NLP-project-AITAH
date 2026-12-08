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
