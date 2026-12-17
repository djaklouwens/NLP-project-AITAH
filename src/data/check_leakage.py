import re
import pandas as pd

# Pas deze drie regels aan zodra src/data/preprocess.py klaar is
DATA_PATH = "data/interim/labeled_threads.parquet"
BODY_COL = "selftext"
COMMENT_COL = "top3_comments_raw"

N_SAMPLES = 5      # Aantal willekeurige posts om zelf door te lezen
MAX_CHARS = 600    # Zet op None om de volledige tekst te tonen

# Herkent de 4 oordelen (incl. punt/spatie/uitgeschreven varianten) en hoofdletter-INFO
LEAK_REGEX = re.compile(
    r"(?i:\b(?:Y\.?\s?T\.?\s?A|N\.?\s?T\.?\s?A|E\.?\s?S\.?\s?H|N\.?\s?A\.?\s?H"
    r"|you(?:'re|re| are) the asshole|not the asshole|not ta"
    r"|everyone sucks here|no assholes? here)\b)|\bINFO\b"
)
EDIT_REGEX = re.compile(r"\b(?:edit|update)\s*\d*\s*[:\-]", re.IGNORECASE)

df = pd.read_parquet(DATA_PATH)
bodies = df[BODY_COL].fillna("").astype(str)
comments = df[COMMENT_COL].fillna("").astype(str)

# 1. Volledige scan over alle rijen (niet alleen de steekproef)
comment_hits = comments.str.contains(LEAK_REGEX)
body_leak_hits = bodies.str.contains(LEAK_REGEX)
body_edit_hits = bodies.str.contains(EDIT_REGEX)

print(f"Totaal aantal rijen: {len(df):,}")
print(f"Verdict-labels in '{COMMENT_COL}': {comment_hits.sum():,} ({comment_hits.mean() * 100:.1f}%)")
print(f"Verdict-labels in '{BODY_COL}':    {body_leak_hits.sum():,} ({body_leak_hits.mean() * 100:.1f}%)")
print(f"EDIT/UPDATE in '{BODY_COL}':       {body_edit_hits.sum():,} ({body_edit_hits.mean() * 100:.1f}%)")

# 2. Willekeurige steekproef + gevonden matches bekijken
sample = df.sample(min(N_SAMPLES, len(df)), random_state=42)
for idx, row in sample.iterrows():
    body_text = "" if pd.isna(row[BODY_COL]) else str(row[BODY_COL])
    comment_text = "" if pd.isna(row[COMMENT_COL]) else str(row[COMMENT_COL])

    print("\n" + "=" * 80)
    print(f"ID: {row.get('submission_id', idx)} | Verdict: {row.get('verdict', '?')}")
    print(f"Matches in body:    {sorted(set(LEAK_REGEX.findall(body_text)))} | Edit/Update: {sorted(set(EDIT_REGEX.findall(body_text)))}")
    print(f"Matches in comment: {sorted(set(LEAK_REGEX.findall(comment_text)))}")
    print(f"\n[{BODY_COL}]\n{body_text[:MAX_CHARS]}")
    print(f"\n[{COMMENT_COL}]\n{comment_text[:MAX_CHARS]}")