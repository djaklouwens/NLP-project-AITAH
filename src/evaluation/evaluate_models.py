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

""" RQ1 and RQ2 accuracy evaluation """ 
import pandas as pd
predicted_ver_test_RQ1 = pd.read_parquet('results/tables/rq1_test_predictions.parquet')
predicted_ver_test_RQ2 = pd.read_parquet('results/tables/rq2_test_predictions.parquet')
verdict_test_RQ1 = pd.read_parquet('results/data/test.parquet')
verdict_test_RQ2 = pd.read_parquet('results/data/test.parquet')




from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
def accuracy_evaluation(predict_verdict_test, verdict_test):

    accuracy = accuracy_score(predict_verdict_test, verdict_test)
    return accuracy



""" confusion matrix evaluation """
def confusion_matrix(verdict_true, verdict_pred):

    cm = confusion_matrix(verdict_true, verdict_pred)
    return cm


""" plotting confusion matrix """
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import os
def plot_confusion_matrix(cm):

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Asshole', 'Not the A-hole']
    )

    disp.plot(cmap='Blues')

    plt.title('TF-IDF Confusion Matrix')
    plt.tight_layout()

    # Save confusion matrix as PNG
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig(
        'results/figures/tfidf_confusion_matrix.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()
    plt.close()


""" Summary Table of Classification Metrics """
from sklearn.metrics import classification_report
def classification_metrics_summary(verdict_test, predict_verdict_test):

   report = classification_report(verdict_test, predict_verdict_test, output_dict=True)
   metrics_df = pd.DataFrame(report).transpose()
   return metrics_df





""" generate comparison table for RQ1 and RQ2 """
def generate_comparison_table(metrics_rq1, metrics_rq2):

    comparison_df = pd.DataFrame({
        'RQ1': metrics_rq1.iloc[:-1, 0],
        'RQ2': metrics_rq2.iloc[:-1, 0]
    })
    return comparison_df


def plot_metrics_comparison(comparison_df):

    comparison_df.plot(kind='bar', figsize=(10, 6))
    plt.title('Classification Metrics Comparison: RQ1 vs RQ2')
    plt.ylabel('Score')
    plt.xticks(rotation=0)
    plt.legend(title='Model')
    plt.tight_layout()
    plt.savefig('results/figures/rq1_vs_rq2_metrics.png')
    plt.show()
    plt.close()


def plot_compared_accuracy(accuracy_rq1, accuracy_rq2):

    accuracies = [accuracy_rq1, accuracy_rq2]
    models = ['RQ1', 'RQ2']
    plt.figure(figsize=(8, 6))
    plt.bar(models, accuracies, color=['blue', 'orange'])
    plt.title('Accuracy Comparison: RQ1 vs RQ2')
    plt.ylabel('Accuracy Score')
    plt.ylim(0, 1)
    plt.savefig('results/figures/rq1_vs_rq2_accuracy.png')
    plt.show()
    plt.close()

""" results """

"""accuracy evaluation for RQ1 and RQ2"""
accuracy_rq1 = accuracy_evaluation(predicted_ver_test_RQ1, verdict_test_RQ1)
accuracy_rq2 = accuracy_evaluation(predicted_ver_test_RQ2, verdict_test_RQ2)

""" summary table of classification metrics for RQ1 and RQ2 """
metrics_rq1 = classification_metrics_summary(verdict_test_RQ1, predicted_ver_test_RQ1)
metrics_rq2 = classification_metrics_summary(verdict_test_RQ2, predicted_ver_test_RQ2)

""" comparison table for RQ1 and RQ2 """
comparison_df = generate_comparison_table(metrics_rq1, metrics_rq2)

""" plot comparison of classification metrics """
plot_metrics_comparison(comparison_df)

""" plot compared accuracy """
plot_compared_accuracy(accuracy_rq1, accuracy_rq2)

""" save results to CSV """
comparison_df.to_csv('results/tables/model_metrics_comparison.csv', index=False)

""" save results to LaTeX """
comparison_df.to_latex('results/tables/model_metrics_comparison.tex', index=False)

"""" plot confusion matrices for RQ1 and RQ2 """
cm_rq1 = confusion_matrix(verdict_test_RQ1, predicted_ver_test_RQ1)
cm_rq2 = confusion_matrix(verdict_test_RQ2, predicted_ver_test_RQ2)

plot_confusion_matrix(cm_rq1)
plot_confusion_matrix(cm_rq2)

"""" plot bar chart comparing classification metrics for RQ1 and RQ2 """
plot_metrics_comparison(comparison_df)
plot_compared_accuracy(accuracy_rq1, accuracy_rq2)
