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
