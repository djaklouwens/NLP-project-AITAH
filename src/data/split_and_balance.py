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
