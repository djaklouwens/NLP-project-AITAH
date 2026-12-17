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

import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import sklearn

predicted_ver_test_RQ1 = pd.read_parquet('results/tables/rq1_test_predictions.parquet')
predicted_ver_test_RQ2 = pd.read_parquet('results/tables/rq2_test_predictions.parquet')

verdict_test_RQ1 = pd.read_parquet('results/data/test.parquet')
verdict_test_RQ2 = pd.read_parquet('results/data/test.parquet')

tfidf_logreg_rq1 = joblib.load('models/rq1_comments_tfidf_logreg.joblib')
tfidf_logreg_rq2 = joblib.load('models/rq2_posts_tfidf_logreg.joblib')

prob_rq1 = pd.read_parquet('results/tables/rq1_test_predictions.parquet')['rq1_prob_yta']
prob_rq2 = pd.read_parquet('results/tables/rq2_test_predictions.parquet')['rq2_prob_yta']




def merged(predicted_verdict_rq1, predicted_verdict_rq2)

    merged_df = pd.merge(predicted_verdict_rq1, predicted_verdict_rq2, on='submission_id', suffixes=('_rq1', '_rq2'))
    
    return merged_df


from sklearn.metrics import cohen_kappa_score

def alignment_metrics(predicted_verdict_rq1, predicted_verdict_rq2, merged_df):

    agreement = merged_df['prediction_rq1'] == merged_df['prediction_rq2']
    agreement_rate = agreement.mean()
    cohen_kappa = cohen_kappa_score(merged_df['prediction_rq1'], merged_df['prediction_rq2'])
   
    return agreement_rate, cohen_kappa

def alignment_matrix(predicted_verdict_rq1, predicted_verdict_rq2):
    
    alignment_df = pd.DataFrame({'RQ1': predicted_verdict_rq1, 'RQ2': predicted_verdict_rq2})
    alignment_matrix = pd.crosstab(alignment_df['RQ1'], alignment_df['RQ2'], rownames=['RQ1'], colnames=['RQ2'])
    
    return alignment_matrix

def scatter_plot_probabilities(prob_rq1, prob_rq2):

    
    plt.figure(figsize=(8, 6))
    plt.scatter(prob_rq1, prob_rq2, alpha=0.5)
    plt.xlabel('RQ1 Predicted YTA Probability')
    plt.ylabel('RQ2 Pedicted YTA Probability')
    plt.title('Scatter Plot of RQ1 vs RQ2 Predicted Probabilities')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/figures/rq3_probability_scatter.png', dpi=300)
    plt.show()


def disagreement_cases(merged_df, tfidf_logreg_rq1, tfidf_logreg_rq2):

    # Select submissions where RQ1 and RQ2 disagree
    disagreement_df = merged_df[
        merged_df['prediction_rq1'] != merged_df['prediction_rq2']
    ].copy()

    # Get TF-IDF feature names
    feature_names_rq1 = tfidf_logreg_rq1.named_steps['tfidf'].get_feature_names_out()
    feature_names_rq2 = tfidf_logreg_rq2.named_steps['tfidf'].get_feature_names_out()

    # Transform post and comment text into TF-IDF matrices
    post_tfidf = tfidf_logreg_rq1.named_steps['tfidf'].transform(disagreement_df['post_clean'])
    comments_tfidf = tfidf_logreg_rq2.named_steps['tfidf'].transform(disagreement_df['comments_clean'])

    # Extract the features with a non-zero TF-IDF value
    disagreement_df['post_features'] = [
        feature_names_rq1[row.nonzero()[1]].tolist()
        for row in post_tfidf
    ]

    disagreement_df['comment_features'] = [
        feature_names_rq2[row.nonzero()[1]].tolist()
        for row in comments_tfidf
    ]

    return disagreement_df


merged_ = merged(predicted_ver_test_RQ1, predicted_ver_test_RQ2)
agreement_rate, cohen_kappa = alignment_metrics(merged_['prediction_rq1'], merged_['prediction_rq2'], merged_)
agreement_matrix = alignment_matrix(merged_['prediction_rq1'], merged_['prediction_rq2'])
agreement_matrix.savefig('results/figures/rq3_alignment_heatmap.png', dpi=300)
scatter_plot_prob = scatter_plot_probabilities(merged_['probability_rq1'], merged_['probability_rq2'])
scatter_plot_prob.savefig('results/figures/rq3_probability_scatter.png', dpi=300)
disagreement_df_rq1 = disagreement_cases(merged_, tfidf_logreg_rq1, tfidf_logreg_rq2)['post_features']
disagreement_df_rq2 = disagreement_cases(merged_, tfidf_logreg_rq1, tfidf_logreg_rq2)['comment_features']







   