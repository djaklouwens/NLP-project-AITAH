"""
Central configuration module for the r/AmItheAsshole (AITA) NLP verdict prediction project.

Purpose:
    Define all file paths, Pushshift schema column names, verdict acronym regex patterns,
    preprocessing settings, random seeds, and model hyperparameters in one place so that
    all pipeline scripts remain consistent and reproducible.

Configuration to define:
    - Directory paths: RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR.
    - Submission columns to keep: ['id', 'name', 'title', 'selftext', 'score', 'num_comments',
      'upvote_ratio', 'removed_by_category', 'edited'].
    - Comment columns to keep: ['body', 'link_id', 'parent_id', 'score', 'author', 'stickied',
      'distinguished', 'controversiality', 'edited'].
    - Verdict labels: target classes ('YTA', 'NTA') and comprehensive case-insensitive regex
      patterns matching acronym variants (e.g., YTA, Y.T.A., you're the asshole, NTA, N.T.A.,
      not the asshole) for both label extraction and acronym stripping.
    - Reproducibility & modeling constants: RANDOM_SEED (e.g., 42), TEST_SIZE (e.g., 0.2),
      TOP_K_COMMENTS (3), TF-IDF parameters (ngram_range, max_features, min_df), and
      Logistic Regression parameters (C, max_iter, solver).

Outputs:
    None (imported as constants/dataclasses by other modules).
"""
