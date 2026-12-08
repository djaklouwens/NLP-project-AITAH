"""
Analyze alignment and disagreement between comment-based (RQ1) and post-based (RQ2)
verdict predictions on unseen test threads.

Research Question (RQ3):
    Does the predicted verdict of a submission based on its top comments align with the
    predicted verdict based on its post body, and why do they align or disagree?

Purpose:
    1. Merge results/tables/rq1_test_predictions.parquet and
       results/tables/rq2_test_predictions.parquet on 'submission_id' along with metadata
       ('controversiality', 'upvote_ratio', 'score', 'post_clean', 'comments_clean').
    2. Compute overall alignment metrics: exact agreement rate (%), Cohen's Kappa, and
       correlation between RQ1 and RQ2 predicted YTA probabilities (Pearson/Spearman).
    3. Build a 2x2 prediction alignment matrix (RQ1 YTA/NTA vs RQ2 YTA/NTA) and break down
       accuracy when both models agree versus when they disagree.
    4. Explain model disagreements using the saved TF-IDF + Logistic Regression pipelines:
       for disagreement cases (e.g., RQ1=YTA & RQ2=NTA, or RQ1=NTA & RQ2=YTA), compute
       per-document top contributing TF-IDF terms (tfidf_value * logreg_coef) from both
       models to show which words drove each model's decision.
    5. Check whether disagreement correlates with thread 'controversiality' or 'upvote_ratio'.

Inputs:
    - results/tables/rq1_test_predictions.parquet
    - results/tables/rq2_test_predictions.parquet
    - data/processed/test.parquet
    - models/rq1_comments_tfidf_logreg.joblib
    - models/rq2_posts_tfidf_logreg.joblib

Outputs:
    - results/tables/rq3_alignment_metrics.csv: Agreement rate, Cohen's Kappa, probability
      correlation, and accuracy stratified by agreement/disagreement.
    - results/figures/rq3_alignment_heatmap.png: 2x2 contingency heatmap of RQ1 vs RQ2 verdicts.
    - results/figures/rq3_probability_scatter.png: Scatter plot of RQ1 vs RQ2 YTA probabilities.
    - results/error_analysis/rq3_disagreement_cases.csv: Detailed inspection table of
      disagreement threads with top contributing RQ1 and RQ2 features for qualitative analysis.
"""
