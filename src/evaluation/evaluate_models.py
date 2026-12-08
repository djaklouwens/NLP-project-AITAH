"""
Evaluate RQ1 (comment-based) and RQ2 (post-based) models using standard classification metrics.

Purpose:
    1. Load results/tables/rq1_test_predictions.parquet and
       results/tables/rq2_test_predictions.parquet.
    2. Compute Accuracy, Precision, Recall, and F1-score (both per-class for YTA/NTA and
       macro/weighted averages) for RQ1 and RQ2 against the ground-truth verdict.
    3. Generate side-by-side metric comparison tables (CSV and LaTeX format) for direct
       inclusion in Sections 4 and 5 of the paper.
    4. Plot and save normalized and raw confusion matrices for both models, as well as
       a visual bar chart comparing Accuracy, Precision, Recall, and F1-score across RQ1/RQ2.

Inputs:
    - results/tables/rq1_test_predictions.parquet
    - results/tables/rq2_test_predictions.parquet

Outputs:
    - results/tables/model_metrics_comparison.csv: Summary table of Accuracy, Precision,
      Recall, and F1-score for RQ1 and RQ2.
    - results/tables/model_metrics_comparison.tex: LaTeX-formatted metrics table.
    - results/figures/rq1_confusion_matrix.png: Confusion matrix for RQ1.
    - results/figures/rq2_confusion_matrix.png: Confusion matrix for RQ2.
    - results/figures/rq1_vs_rq2_metrics.png: Grouped bar chart of classification metrics.
"""
