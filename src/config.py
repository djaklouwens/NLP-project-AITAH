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
from pathlib import Path

# ---------------------------------------------------------------- paths (both modules)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERIM_DATA_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------- labels (split_and_balance)
VERDICT_LABELS = ["YTA", "NTA"]

# ---------------------------------------------------------------- verdict stripping (preprocess)
# Building blocks: separators between letters ("Y.T.A", "y t a", "N-T-A"), spellings of
# "asshole" ("a**hole", "a$$hole") and of "you're".
_SEP = r"[\s.\-*_]*"
_ASS = r"a(?:ss|\*{1,3}|s\*{1,2}|\$\$)hole"
_YOU = r"(?:you\s*['\u2019]?\s*re|you\s+are|u\s+r|ur)"


def _acronym(letters: str) -> str:
    """'yta' -> r'\\by[sep]t[sep]a\\b' so Y.T.A., Y T A and YTA all match."""
    return r"\b" + _SEP.join(letters) + r"\b"


# ORDER MATTERS: longer phrases first, so "you're not the asshole" is removed as a whole
# instead of first matching "not the asshole" and leaving "you're" (or worse, leaving "not").
VERDICT_STRIP_PATTERNS = [
    rf"\b{_YOU}\s+not\s+the\s+{_ASS}\b",                 # you're not the asshole  (NTA)
    rf"\bnot\s+the\s+{_ASS}\b",                           # not the asshole         (NTA)
    rf"\b{_YOU}\s+(?:\w+\s+)?the\s+{_ASS}\b",             # you're (totally) the asshole (YTA)
    r"\beveryone\s+sucks\s+here\b",                       # ESH written out
    rf"\bno\s+{_ASS}s\s+here\b",                          # NAH written out
    _acronym("ywnbta"),                                   # you would not be the asshole
    _acronym("ywbta"),                                    # you would be the asshole
    _acronym("yta"),
    _acronym("nta"),
    _acronym("esh"),
    _acronym("nah"),
    _acronym("info"),
]

# Single tokens that may NOT appear in comments_tokens after cleaning (leakage check).
VERDICT_LEAK_TOKENS = ["yta", "nta", "esh", "nah", "info", "ywbta", "ywnbta"]

# Not in the instructions: also strip verdicts from the post body (protects RQ2 against
# "EDIT: ok, I'm the asshole" added by OP). Default False = exactly the agreed instructions.
STRIP_VERDICTS_FROM_POSTS = False

# ---------------------------------------------------------------- split (split_and_balance)
RANDOM_SEED = 42
TEST_SIZE = 0.2
MAKE_BALANCED_TEST_VIEW = False   # True -> also write data/processed/test_balanced.parquet
