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

from pathlib import Path
import re

# =============================================================================
# 1. Directory & File Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
ERROR_ANALYSIS_DIR = RESULTS_DIR / "error_analysis"

RAW_SUBMISSIONS_FILE = RAW_DATA_DIR / "amitheasshole_submissions.ndjson"
RAW_COMMENTS_FILE = RAW_DATA_DIR / "amitheasshole_comments.ndjson"

# Interim & processed filepaths
SUBMISSIONS_CLEAN_FILE = INTERIM_DATA_DIR / "submissions_clean.parquet"
COMMENTS_LINKED_FILE = INTERIM_DATA_DIR / "comments_linked.parquet"
LABELED_THREADS_FILE = INTERIM_DATA_DIR / "labeled_threads.parquet"

PREPROCESSED_THREADS_FILE = PROCESSED_DATA_DIR / "preprocessed_threads.parquet"
TRAIN_BALANCED_FILE = PROCESSED_DATA_DIR / "train_balanced.parquet"
TEST_FILE = PROCESSED_DATA_DIR / "test.parquet"

# Saved models
RQ1_MODEL_FILE = MODELS_DIR / "rq1_comments_tfidf_logreg.joblib"
RQ2_MODEL_FILE = MODELS_DIR / "rq2_posts_tfidf_logreg.joblib"

# Results
RQ1_PREDICTIONS_FILE = TABLES_DIR / "rq1_test_predictions.parquet"
RQ2_PREDICTIONS_FILE = TABLES_DIR / "rq2_test_predictions.parquet"

# =============================================================================
# 2. Pushshift Dataset Schema & Filtering Constants
# =============================================================================
SUBMISSION_COLUMNS = [
    "id",
    "name",
    "title",
    "selftext",
    "score",
    "num_comments",
    "upvote_ratio",
    "removed_by_category",
    "edited",
]

COMMENT_COLUMNS = [
    "body",
    "link_id",
    "parent_id",
    "score",
    "author",
    "stickied",
    "distinguished",
    "controversiality",
    "edited",
]

MISSING_TEXT_MARKERS = {"[removed]", "[deleted]", ""}
AUTOMOD_AUTHOR = "AutoModerator"
BOT_AUTHORS = {"AutoModerator", "Judgement_Bot_AITA", "[deleted]"}

# =============================================================================
# 3. Verdicts & Regex Patterns (Label Extraction & Acronym Stripping)
# =============================================================================
TARGET_VERDICTS = ("YTA", "NTA")
TOP_K_COMMENTS = 3

# Regex patterns to extract verdict labels from comment text (case-insensitive)
VERDICT_EXTRACTION_PATTERNS = {
    "YTA": re.compile(
        r"\b(?:y\.?t\.?a\.?|ywbta|you(?:'re| are)\s+the\s+asshole)\b",
        flags=re.IGNORECASE,
    ),
    "NTA": re.compile(
        r"\b(?:n\.?t\.?a\.?|ywnbta|not\s+the\s+asshole)\b",
        flags=re.IGNORECASE,
    ),
}

# Wider regex pattern to strip verdict acronyms from comment text for preprocessing
VERDICT_STRIP_PATTERN = re.compile(
    r"\b(?:"
    r"y\.?t\.?a\.?|n\.?t\.?a\.?|e\.?s\.?h\.?|n\.?a\.?h\.?|i\.?n\.?f\.?o\.?|"
    r"y\.?w\.?b\.?t\.?a\.?|y\.?w\.?n\.?b\.?t\.?a\.?|"
    r"you(?:'re| are)\s+(?:definitely\s+|totally\s+|100%\s+)?the\s+asshole|"
    r"(?:you(?:'re| are)\s+)?not\s+the\s+asshole|"
    r"everyone\s+sucks\s+here|"
    r"no\s+assholes?\s+here"
    r")\b",
    flags=re.IGNORECASE,
)

# =============================================================================
# 4. Reproducibility, Split & Model Hyperparameters
# =============================================================================
RANDOM_SEED = 42
TEST_SIZE = 0.2
BALANCE_TEST_SET = False  # Whether to balance the test set for evaluation (default: False)

TFIDF_PARAMS = {
    "ngram_range": (1, 2),       # Unigrams + bigrams
    "max_features": 20_000,
    "min_df": 5,
    "max_df": 0.95,
    "sublinear_tf": True,
    "lowercase": False,          # We will lowercase text in preprocessing, so no need to lowercase again in TF-IDF vectorizer
}

LOGREG_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": RANDOM_SEED,
}

TOP_N_FEATURES = 25  # Number of top features to display in model interpretation (e.g., top positive/negative coefficients)


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        ERROR_ANALYSIS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
