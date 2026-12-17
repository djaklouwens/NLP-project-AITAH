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


from collections import defaultdict
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

INTERIM_DIR = Path(getattr(config, "INTERIM_DATA_DIR", "data/interim"))
RESULTS_DIR = Path(getattr(config, "RESULTS_DIR", "results"))

SUBS_PATH = INTERIM_DIR / "submissions_clean.parquet"
COMS_PATH = INTERIM_DIR / "comments_linked.parquet"
OUT_THREADS_PATH = INTERIM_DIR / "labeled_threads.parquet"
OUT_CSV_PATH = RESULTS_DIR / "tables" / "verdict_distribution_raw.csv"
OUT_PNG_PATH = RESULTS_DIR / "figures" / "verdict_distribution.png"

TARGET_VERDICTS = set(getattr(config, "TARGET_VERDICTS", ("YTA", "NTA")))
TOP_K = int(getattr(config, "TOP_K_COMMENTS", 3))

VERDICT_REGEX = re.compile(r"\b(Y\.?T\.?A|N\.?T\.?A|E\.?S\.?H|N\.?A\.?H|I\.?N\.?F\.?O)\b", re.IGNORECASE)
BOT_REGEX = re.compile(r"^(?:automoderator|judgement_bot_aita|aita_bot|remindmebot|.*_bot)$", re.IGNORECASE)


def get_unambiguous_verdict(text):
    if not isinstance(text, str):
        return None
    matches = {m.replace(".", "").upper() for m in VERDICT_REGEX.findall(text)}
    return next(iter(matches)) if len(matches) == 1 else None


def run(include_direct_subcomments=True, force: bool = False):
    if (
        not force
        and OUT_THREADS_PATH.exists()
        and OUT_CSV_PATH.exists()
        and OUT_PNG_PATH.exists()
    ):
        print(f"[extract_labels] Outputs exist, skipping (use --force to rebuild)")
        return

    t0 = time.perf_counter()
    OUT_THREADS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Laad schone submissions en gekoppelde comments
    print("[1/4] Laden van interim parquet-bestanden...")
    subs = pd.read_parquet(SUBS_PATH)
    subs["submission_id"] = subs["id"].astype(str)

    coms = pd.read_parquet(COMS_PATH, columns=[
        "name", "link_id", "parent_id", "author", "body",
        "score", "stickied", "distinguished", "controversiality", "is_top_level",
    ])

    # 2. Verwijder bots, moderators en verwijderde comments
    is_bot = (
        coms["author"].fillna("").str.strip().str.match(BOT_REGEX)
        | coms["stickied"].fillna(False)
        | coms["distinguished"].fillna("").str.lower().isin({"moderator", "admin"})
    )
    is_deleted = coms["body"].fillna("").str.strip().str.lower().isin({"", "[deleted]", "[removed]"})
    coms = coms.loc[~is_bot & ~is_deleted].copy()

    # 3. Bepaal ground-truth verdict op basis van de hoogst scorende top-level comment
    print("[2/4] Bepalen van ground-truth YTA/NTA verdicts...")
    top_level = coms.loc[coms["is_top_level"]].copy()
    top_level["verdict"] = top_level["body"].map(get_unambiguous_verdict)

    winning = (
        top_level.dropna(subset=["verdict"])
        .sort_values(["link_id", "score"], ascending=[True, False])
        .drop_duplicates("link_id")
        .loc[:, ["link_id", "verdict"]]
        .rename(columns={"link_id": "name"})
    )
    valid_verdicts = winning.loc[winning["verdict"].isin(TARGET_VERDICTS)]
    subs_labeled = subs.merge(valid_verdicts, on="name", how="inner")

    # 4. Selecteer top-3 top-level comments + directe sub-comments (1 niveau diep)
    print(f"[3/4] Aggregeren van top-{TOP_K} comments voor {len(subs_labeled):,} posts...")
    coms_kept = coms.loc[coms["link_id"].isin(set(subs_labeled["name"]))]

    top3 = (
        coms_kept.loc[coms_kept["is_top_level"]]
        .sort_values(["link_id", "score"], ascending=[True, False])
        .groupby("link_id", sort=False)
        .head(TOP_K)
    )

    replies_by_parent = defaultdict(list)
    if include_direct_subcomments:
        sub_df = coms_kept.loc[
            ~coms_kept["is_top_level"] & coms_kept["parent_id"].isin(set(top3["name"]))
        ].sort_values("score", ascending=False)
        for parent_id, body, controv in zip(sub_df["parent_id"], sub_df["body"], sub_df["controversiality"]):
            replies_by_parent[parent_id].append((body.strip(), float(controv)))

    top3_by_post = defaultdict(list)
    for link_id, cname, body, controv in zip(top3["link_id"], top3["name"], top3["body"], top3["controversiality"]):
        top3_by_post[link_id].append((cname, body.strip(), float(controv)))

    thread_rows = []
    for link_id, items in top3_by_post.items():
        parts, controvs = [], []
        for rank, (cname, body, controv) in enumerate(items, start=1):
            parts.append(f"[TOP COMMENT {rank}]\n{body}")
            controvs.append(controv)
            for reply_body, reply_controv in replies_by_parent.get(cname, ()):
                parts.append(f"[SUB-COMMENT]\n{reply_body}")
                controvs.append(reply_controv)
        thread_rows.append({
            "name": link_id,
            "top3_comments_raw": "\n\n".join(parts),
            "controversiality": round(sum(controvs) / len(controvs), 6) if controvs else 0.0,
        })

    final_cols = [
        "submission_id", "name", "title", "selftext",
        "top3_comments_raw", "verdict", "score", "upvote_ratio", "controversiality",
    ]
    labeled_threads = subs_labeled.merge(pd.DataFrame(thread_rows), on="name", how="inner")[final_cols]
    labeled_threads.to_parquet(OUT_THREADS_PATH, index=False)

    # 5. Verdict-verdeling opslaan als CSV en bar chart
    print("[4/4] Opslaan van verdict-verdeling (CSV & PNG)...")
    counts = labeled_threads["verdict"].value_counts().reindex(["NTA", "YTA"], fill_value=0)
    dist_df = pd.DataFrame({
        "verdict": counts.index,
        "count": counts.values,
        "percentage": (counts.values / len(labeled_threads) * 100).round(2),
    })
    dist_df.to_csv(OUT_CSV_PATH, index=False)

    ax = dist_df.plot.bar(x="verdict", y="count", legend=False, color=["#2b7bba", "#d95f02"], rot=0, figsize=(6, 4))
    ax.set_title("Raw Ground-Truth Verdict Distribution (NTA vs. YTA)")
    ax.set_xlabel("Verdict")
    ax.set_ylabel("Number of Submissions")
    plt.tight_layout()
    plt.savefig(OUT_PNG_PATH, dpi=300)
    plt.close()

    print(f"\nKlaar in {time.perf_counter() - t0:.1f}s ({len(labeled_threads):,} posts).")
    print(dist_df.to_string(index=False))
    return labeled_threads, dist_df


if __name__ == "__main__":
    run()