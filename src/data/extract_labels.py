"""
Extract ground-truth AITA verdicts and aggregate the top 3 comments (with sub-comments)
per submission.

Purpose:
    1. Load data/interim/submissions_clean.parquet and data/interim/comments_linked.parquet.
    2. Identify the ground-truth verdict ('YTA' or 'NTA') for each submission based on the
       highest-scoring top-level comment containing an unambiguous verdict acronym (excluding
       AutoModerator/bot comments). Drop submissions without a valid YTA/NTA verdict.
    3. For each kept submission, select the top 3 non-bot top-level comments ranked by 'score'
       (descending).
    4. Optionally attach each top-3 comment's direct/nested sub-comments (matched via
       'parent_id') and concatenate them into a single comment-thread text field per submission.
    5. Compute and save ground-truth verdict distribution statistics (counts and percentages
       of YTA vs NTA) for the final report.

Inputs:
    - data/interim/submissions_clean.parquet
    - data/interim/comments_linked.parquet

Outputs:
    - data/interim/labeled_threads.parquet: One row per submission containing 'submission_id',
      'name', 'title', 'selftext', 'top3_comments_raw', 'verdict', 'score', 'upvote_ratio',
      and aggregated comment 'controversiality'.
    - results/tables/verdict_distribution_raw.csv: Class distribution table before balancing.
    - results/figures/verdict_distribution.png: Bar chart of raw YTA vs NTA counts.
"""
