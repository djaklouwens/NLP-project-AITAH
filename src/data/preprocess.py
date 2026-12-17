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

from __future__ import annotations

import html
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from src import config
from src.progress import ProgressReporter, get_progress

INPUT_PATH = Path(config.INTERIM_DATA_DIR) / "labeled_threads.parquet"
OUTPUT_PATH = Path(config.PROCESSED_DATA_DIR) / "preprocessed_threads.parquet"
AUDIT_PATH = Path(config.RESULTS_DIR) / "tables" / "preprocessing_audit.csv"

POST_COL = "selftext"
COMMENTS_COL = "top3_comments_raw"

VERDICT_RE = re.compile("|".join(f"(?:{p})" for p in config.VERDICT_STRIP_PATTERNS),
                        flags=re.IGNORECASE)

CLEAN_VERDICT_RE = re.compile(
    "|".join(f"(?:{p})" for p in config.VERDICT_PHRASE_PATTERNS)
    + r"|\b(?:" + "|".join(config.VERDICT_LEAK_TOKENS) + r")\b",
    flags=re.IGNORECASE,
)

MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:[^)]*)\)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)

APOSTROPHE_RE = re.compile(r"['\u2019\u2018`]")
NON_WORD_RE = re.compile(r"[^\w\s]|_")

WHITESPACE_RE = re.compile(r"\s+")

DELETED_MARKERS = {"[deleted]", "[removed]"}


def strip_verdicts(text: str) -> str:
    return VERDICT_RE.sub(" ", text)


def clean_text(text: str, remove_verdicts: bool) -> str:
    if not isinstance(text, str) or text.strip() in DELETED_MARKERS:
        return ""

    text = html.unescape(text)

    if remove_verdicts:
        text = strip_verdicts(text)

    text = text.lower()

    text = MARKDOWN_LINK_RE.sub(r" \1 ", text)
    text = URL_RE.sub(" ", text)

    text = APOSTROPHE_RE.sub("", text)
    text = NON_WORD_RE.sub(" ", text)

    text = WHITESPACE_RE.sub(" ", text).strip()

    if remove_verdicts:
        text = CLEAN_VERDICT_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text).strip()

    return text


def tokenize(clean: str) -> list[str]:
    return clean.split() if clean else []


def has_verdict(text) -> bool:
    return isinstance(text, str) and VERDICT_RE.search(text) is not None


def count_leaks(clean_texts: pd.Series, token_lists: pd.Series) -> tuple[int, int]:
    leak_tokens = {t.lower() for t in config.VERDICT_LEAK_TOKENS}
    regex_hits = int(clean_texts.apply(lambda t: CLEAN_VERDICT_RE.search(t) is not None).sum())
    token_hits = int(token_lists.apply(lambda toks: bool(leak_tokens.intersection(toks))).sum())
    return regex_hits, token_hits


def run(
    force: bool = False,
    progress: ProgressReporter | None = None,
) -> pd.DataFrame:
    progress = get_progress(progress, "preprocess")
    progress.start(total_steps=4)

    if OUTPUT_PATH.exists() and not force:
        progress.skip(f"{OUTPUT_PATH} already exists; use --force to rebuild")
        return pd.read_parquet(OUTPUT_PATH)

    progress.step(f"Load labeled threads from {INPUT_PATH}.")
    df = pd.read_parquet(INPUT_PATH)
    n_in = len(df)
    progress.detail(f"Loaded {n_in:,} threads.")

    progress.step("Clean post and comment text, remove RQ1 verdict terms, and tokenize.")
    raw_comment_hits = int(df[COMMENTS_COL].apply(has_verdict).sum())

    df["comments_clean"] = df[COMMENTS_COL].apply(clean_text, remove_verdicts=True)
    strip_posts = bool(getattr(config, "STRIP_VERDICTS_FROM_POSTS", False))
    df["post_clean"] = df[POST_COL].apply(clean_text, remove_verdicts=strip_posts)

    df["post_tokens"] = df["post_clean"].apply(tokenize)
    df["comments_tokens"] = df["comments_clean"].apply(tokenize)

    progress.step("Drop empty model inputs and verify that comment verdict leakage is absent.")
    empty_post = df["post_clean"].str.len() == 0
    empty_comments = df["comments_clean"].str.len() == 0
    df = df.loc[~(empty_post | empty_comments)].reset_index(drop=True)
    n_out = len(df)

    regex_left, tokens_left = count_leaks(df["comments_clean"], df["comments_tokens"])
    if regex_left or tokens_left:
        raise ValueError(
            f"Verdict leakage: {regex_left} comment rows still match the verdict regex and "
            f"{tokens_left} rows contain a forbidden token. Extend VERDICT_STRIP_PATTERNS."
        )

    progress.detail(
        f"Retained {n_out:,} threads; {raw_comment_hits:,} comment rows contained "
        "verdict terms before cleaning."
    )
    progress.step(f"Save processed threads to {OUTPUT_PATH} and audit to {AUDIT_PATH}.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    audit = pd.DataFrame(
        [
            ("threads_in", n_in),
            ("comment_rows_with_verdict_before_cleaning", raw_comment_hits),
            ("verdicts_stripped_from_posts", int(strip_posts)),
            ("dropped_empty_post", int(empty_post.sum())),
            ("dropped_empty_comments", int(empty_comments.sum())),
            ("dropped_total", n_in - n_out),
            ("threads_out", n_out),
            ("comment_rows_matching_verdict_regex_after", regex_left),
            ("comment_rows_with_forbidden_token_after", tokens_left),
            ("acronym_removal_verified", int(regex_left == 0 and tokens_left == 0)),
            ("mean_post_tokens", round(df["post_tokens"].str.len().mean(), 1) if n_out else 0),
            ("mean_comment_tokens", round(df["comments_tokens"].str.len().mean(), 1) if n_out else 0),
        ],
        columns=["metric", "value"],
        dtype=object,
    )
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(AUDIT_PATH, index=False)

    progress.detail(f"Saved {n_out:,} processed threads.")
    progress.complete()
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force="--force" in sys.argv)
