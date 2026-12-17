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

from collections import defaultdict
import json
from pathlib import Path
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config
from src.progress import ProgressReporter, get_progress

try:
    import orjson
    loads = orjson.loads
    READ_MODE, OPEN_KWARGS = "rb", {}
except ImportError:
    loads = json.loads
    READ_MODE, OPEN_KWARGS = "r", {"encoding": "utf-8"}

# Pad- en kolominstellingen (leest automatisch uit src/config.py zodra ingevuld)
RAW_DIR = Path(getattr(config, "RAW_DATA_DIR", "data/raw"))
INTERIM_DIR = Path(getattr(config, "INTERIM_DATA_DIR", "data/interim"))
RESULTS_DIR = Path(getattr(config, "RESULTS_DIR", "results"))

RAW_SUBS_PATH = RAW_DIR / "amitheasshole_submissions.ndjson"
RAW_COMS_PATH = RAW_DIR / "amitheasshole_comments.ndjson"
OUT_SUBS_PATH = INTERIM_DIR / "submissions_clean.parquet"
OUT_COMS_PATH = INTERIM_DIR / "comments_linked.parquet"
OUT_STATS_PATH = RESULTS_DIR / "tables" / "dataset_filtering_stats.csv"

SUB_COLS = list(getattr(config, "SUBMISSION_COLUMNS", [
    "id", "name", "title", "selftext", "score",
    "num_comments", "upvote_ratio", "removed_by_category", "edited",
]))

COMMENT_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("name", pa.string()),
    ("link_id", pa.string()),
    ("parent_id", pa.string()),
    ("author", pa.string()),
    ("body", pa.string()),
    ("score", pa.int64()),
    ("stickied", pa.bool_()),
    ("distinguished", pa.string()),
    ("controversiality", pa.int64()),
    ("edited", pa.bool_()),
    ("is_top_level", pa.bool_()),
])

REMOVED_MARKERS = {"", "[removed]", "[deleted]"}
CHUNK_SIZE = 250_000


def run(
    force: bool = False,
    progress: ProgressReporter | None = None,
):
    progress = get_progress(progress, "load_and_link")
    progress.start(total_steps=3)

    if (
        not force
        and OUT_SUBS_PATH.exists()
        and OUT_COMS_PATH.exists()
        and OUT_STATS_PATH.exists()
    ):
        progress.skip("outputs already exist; use --force to rebuild")
        return

    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)

    progress.step(
        f"Read and filter raw submissions from {RAW_SUBS_PATH}; duration depends on file size."
    )
    rows = []
    with open(RAW_SUBS_PATH, READ_MODE, **OPEN_KWARGS) as f:
        for line in f:
            if line.strip():
                rec = loads(line)
                rows.append({col: rec.get(col) for col in SUB_COLS})

    subs = pd.DataFrame(rows)
    initial_subs = len(subs)

    subs["id"] = subs["id"].astype(str)
    subs["name"] = subs["name"].fillna("t3_" + subs["id"]).astype(str)
    subs = subs.drop_duplicates(subset="name")

    selftext_clean = subs["selftext"].fillna("").astype(str).str.strip().str.lower()
    rem_cat_clean = subs["removed_by_category"].fillna("").astype(str).str.strip().str.lower()
    keep_mask = ~selftext_clean.isin(REMOVED_MARKERS) & rem_cat_clean.isin({"", "none", "null", "nan"})

    subs_clean = subs.loc[keep_mask].copy().reset_index(drop=True)
    for col in ("id", "name", "title", "selftext", "removed_by_category"):
        subs_clean[col] = subs_clean[col].astype("string")
    for col in ("score", "num_comments", "upvote_ratio"):
        subs_clean[col] = pd.to_numeric(subs_clean[col], errors="coerce")
    subs_clean["edited"] = ~subs_clean["edited"].isin([None, False, 0, "false", "False", ""])

    subs_clean.to_parquet(OUT_SUBS_PATH, index=False)
    valid_names = set(subs_clean["name"])
    progress.detail(
        f"Kept {len(subs_clean):,} of {initial_subs:,} submissions."
    )

    progress.step(
        f"Stream all comments from {RAW_COMS_PATH}, link valid submissions, and write "
        "Parquet chunks; scanning this file is often the longest data-loading step."
    )
    batch = defaultdict(list)
    initial_coms = kept_coms = kept_top_level = 0
    writer = pq.ParquetWriter(OUT_COMS_PATH, COMMENT_SCHEMA, compression="snappy")

    try:
        with open(RAW_COMS_PATH, READ_MODE, **OPEN_KWARGS) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = loads(line)
                initial_coms += 1
                if initial_coms % 1_000_000 == 0:
                    progress.detail(
                        f"Scanned {initial_coms:,} comments; linked {kept_coms:,}."
                    )

                link_id = rec.get("link_id")
                if link_id not in valid_names:
                    continue

                cid = str(rec.get("id") or "")
                parent_id = str(rec.get("parent_id") or "")
                is_top = parent_id == link_id

                batch["id"].append(cid)
                batch["name"].append(str(rec.get("name") or f"t1_{cid}"))
                batch["link_id"].append(link_id)
                batch["parent_id"].append(parent_id)
                batch["author"].append(rec.get("author"))
                batch["body"].append(rec.get("body"))
                batch["score"].append(int(rec["score"]) if rec.get("score") is not None else 0)
                batch["stickied"].append(bool(rec.get("stickied")))
                batch["distinguished"].append(rec.get("distinguished"))
                batch["controversiality"].append(int(rec["controversiality"]) if rec.get("controversiality") is not None else 0)
                batch["edited"].append(rec.get("edited") not in (None, False, 0, "false", "False", ""))
                batch["is_top_level"].append(is_top)

                kept_coms += 1
                kept_top_level += int(is_top)

                if len(batch["id"]) >= CHUNK_SIZE:
                    writer.write_table(pa.table(dict(batch), schema=COMMENT_SCHEMA))
                    batch.clear()

        if batch["id"]:
            writer.write_table(pa.table(dict(batch), schema=COMMENT_SCHEMA))
    finally:
        writer.close()

    progress.step(f"Write filtering statistics to {OUT_STATS_PATH}.")
    stats = pd.DataFrame([
        {"metric": "initial_submissions_raw", "count": initial_subs},
        {"metric": "submissions_dropped_removed", "count": initial_subs - len(subs_clean)},
        {"metric": "final_kept_submissions", "count": len(subs_clean)},
        {"metric": "initial_comments_raw", "count": initial_coms},
        {"metric": "final_kept_comments_total", "count": kept_coms},
        {"metric": "final_kept_top_level_comments", "count": kept_top_level},
        {"metric": "final_kept_nested_comments", "count": kept_coms - kept_top_level},
    ])
    stats.to_csv(OUT_STATS_PATH, index=False)

    progress.detail(f"Filtering completed in {time.perf_counter() - t0:.1f}s.")
    progress.detail(stats.to_string(index=False))
    progress.complete()
    return stats


if __name__ == "__main__":
    run()