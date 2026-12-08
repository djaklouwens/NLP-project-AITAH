"""
Clean and tokenize submission post bodies and top-3 comment texts for NLP modeling.

Purpose:
    Apply standardized text preprocessing to both the post text (RQ2 input) and the top-3
    comment text (RQ1 input) while preventing label leakage in RQ1:
    1. Strip all verdict acronyms and equivalent phrases from comment text (e.g., YTA, Y.T.A.,
       you're the asshole, NTA, N.T.A., not the asshole, ESH, NAH, INFO) using case-insensitive
       regex patterns from src/config.py. Verify no acronym tokens remain in cleaned comments.
    2. Convert all text to lowercase.
    3. Remove URLs (http/https/www/markdown links).
    4. Remove punctuation and special characters while preserving word boundaries.
    5. Collapse redundant whitespace and strip leading/trailing spaces.
    6. Tokenize cleaned text into word tokens (storing both cleaned string and token list,
       or cleaned space-joined tokens ready for TfidfVectorizer).
    7. Drop rows where either cleaned post body or cleaned top-3 comments become empty.

Inputs:
    - data/interim/labeled_threads.parquet

Outputs:
    - data/processed/preprocessed_threads.parquet: Dataset with additional columns
      'post_clean', 'post_tokens', 'comments_clean', and 'comments_tokens'.
    - results/tables/preprocessing_audit.csv: Verification summary confirming acronym removal
      and final post/comment counts.
"""
