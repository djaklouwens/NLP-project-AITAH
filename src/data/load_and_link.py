"""
Load raw Pushshift Reddit submissions and comments for r/AmItheAsshole, recover deleted
post bodies via AutoModerator, and link comments to their parent submissions.

Purpose:
    1. Load raw submission and comment files from data/raw/ (supporting JSONL/CSV/Parquet)
       keeping only the required Pushshift attributes defined in src/config.py.
    2. Link comments to submissions by matching submission['name'] (prefix 't3_') with
       comment['link_id'].
    3. Flag top-level comments where comment['parent_id'] == comment['link_id'] versus
       nested sub-comments/replies.
    4. Handle missing/removed stories: whenever a submission's 'selftext' is '[removed]' or
       '[deleted]' or 'removed_by_category' indicates removal, search linked comments for a
       pinned AutoModerator backup (author == 'AutoModerator', stickied == True,
       distinguished == 'moderator') and extract the preserved original story text.
    5. Drop any submission thread where the original story cannot be recovered.
    6. Record exact filtering statistics (initial counts, recovered AutoMod posts, dropped
       posts, final kept submissions and top-level comments) for the final report.

Inputs:
    - Raw Pushshift submissions file in data/raw/
    - Raw Pushshift comments file in data/raw/

Outputs:
    - data/interim/submissions_clean.parquet: Filtered submissions with recovered 'selftext'.
    - data/interim/comments_linked.parquet: Comments linked to kept submissions with an
      'is_top_level' boolean column.
    - results/tables/dataset_filtering_stats.csv: Summary counts of kept/dropped threads
      and comments.
"""
