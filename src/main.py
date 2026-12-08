"""
End-to-end CLI pipeline runner for the r/AmItheAsshole NLP verdict prediction project.

Purpose:
    Orchestrate all pipeline stages sequentially or selectively via command-line arguments
    (argparse) so the full experiment can be reproduced with a single command:
        1. load_and_link
        2. extract_labels
        3. preprocess
        4. split_and_balance
        5. train_rq1_comments
        6. train_rq2_posts
        7. evaluate_models
        8. analyze_rq3_alignment

CLI Arguments:
    --stages: Optional list of stage names to run (defaults to 'all').
    --force: Boolean flag to overwrite existing intermediate/processed files.

Outputs:
    Executes the selected pipeline modules, logs execution time and status per stage, and
    populates data/interim/, data/processed/, models/, and results/.
"""
