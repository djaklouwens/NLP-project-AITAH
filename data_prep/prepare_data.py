import re
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. DATA LADEN
# ==========================================

SUBMISSIONS_PATH = "aita_submissions.ndjson"
COMMENTS_PATH = "aita_comments.ndjson"


sub_cols = [
    "id", "name", "title", "selftext", "score",
    "num_comments", "upvote_ratio", "removed_by_category", "edited"
]
com_cols = [
    "body", "link_id", "parent_id", "score", "author",
    "stickied", "distinguished", "controversiality", "edited"
]

subs = pd.read_json(SUBMISSIONS_PATH, lines=True)[sub_cols]
coms = pd.read_json(COMMENTS_PATH, lines=True)[com_cols]

# Zorg dat 'name' altijd het t3_-prefix heeft om te matchen met 'link_id'
if not subs["name"].astype(str).str.startswith("t3_").all():
    subs["name"] = "t3_" + subs["id"].astype(str)

print(f"Ruwe submissions: {len(subs)} | Ruwe comments: {len(coms)}")

# ==========================================
# 2. AUTOMODERATOR RECOVERY VOOR VERWIJDERDE POSTS
# ==========================================
is_removed = (
    subs["selftext"].isna()
    | subs["selftext"].isin(["[removed]", "[deleted]", ""])
    | subs["removed_by_category"].notna()
)

# Zoek vastgezette AutoModerator-comments die de originele tekst opslaan
automod_coms = coms[
    (coms["author"] == "AutoModerator")
    & (coms["stickied"] == True)
    & (coms["distinguished"] == "moderator")
].copy()

def extract_automod_story(body: str) -> str | None:
    """Haalt de originele posttekst uit de standaard AITA AutoModerator-copy."""
    if not isinstance(body, str):
        return None
    # AutoModerator citeert de originele tekst vaak na 'AUTOMOD' of onder een scheidingslijn
    match = re.search(r"(?:original post|copy of the post).*?\n+(.*)", body, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
        return text if len(text) > 50 else None
    return None

automod_coms["recovered_text"] = automod_coms["body"].apply(extract_automod_story)
automod_map = (
    automod_coms.dropna(subset=["recovered_text"])
    .drop_duplicates(subset=["link_id"])
    .set_index("link_id")["recovered_text"]
)

# Vul verwijderde posts aan met de herstelde tekst
subs.loc[is_removed, "selftext"] = subs.loc[is_removed, "name"].map(automod_map)

# Verwijder threads die alsnog geen geldige tekst hebben
subs = subs.dropna(subset=["selftext"])
subs = subs[~subs["selftext"].isin(["[removed]", "[deleted]", ""])].copy()
print(f"Submissions na opschonen & AutoMod-recovery: {len(subs)}")

# ==========================================
# 3. TOP-LEVEL COMMENTS & VERDICT EXTRACTIE
# ==========================================
# Filter op top-level comments van echte gebruikers (geen bots/verwijderde comments)
top_coms = coms[
    (coms["parent_id"] == coms["link_id"])
    & (coms["link_id"].isin(subs["name"]))
    & (coms["author"] != "AutoModerator")
    & (~coms["body"].isin(["[removed]", "[deleted]"]))
    & (coms["body"].notna())
].copy()

# Regex om het oordeel uit een comment te halen (alleen YTA en NTA voor binaire classificatie)
# Voeg eventueel ESH|NAH|INFO toe als jullie multi-class willen werken
VERDICT_EXTRACT_RE = re.compile(r"\b(Y\.?T\.?A\.?|N\.?T\.?A\.?)\b", flags=re.IGNORECASE)

def get_verdict(text: str) -> str | None:
    match = VERDICT_EXTRACT_RE.search(str(text))
    if not match:
        return None
    clean_tag = match.group(1).replace(".", "").upper()
    return clean_tag  # 'YTA' of 'NTA'

top_coms["verdict"] = top_coms["body"].apply(get_verdict)

# Sorteer per post op hoogste score
top_coms = top_coms.sort_values(["link_id", "score"], ascending=[True, False])

# Bepaal het ground-truth label op basis van de hoogst gewaardeerde comment met een geldig oordeel
ground_truth = (
    top_coms.dropna(subset=["verdict"])
    .groupby("link_id")
    .first()["verdict"]
    .rename("label")
)

# Selecteer de top 3 top-level comments per post en voeg ze samen
top3_coms = (
    top_coms.groupby("link_id")
    .head(3)
    .groupby("link_id")["body"]
    .apply(lambda texts: " ".join(texts))
    .rename("top3_comments_raw")
)

# Combineer alles in één schone DataFrame
df = (
    subs.set_index("name")
    .join(ground_truth, how="inner")
    .join(top3_coms, how="inner")
    .reset_index()
)

# ==========================================
# 4. REGEX-OPSCHONING (ACRONIEMEN STRIPPEN + PREPROCESSING)
# ==========================================
# Verwijder acroniemen, varianten met punten en uitgeschreven vormen
VERDICT_STRIP_PATTERNS = [
    r"\b[yYnN]\.?[tT]\.?[aA]\.?\b",
    r"\b[eE]\.?[sS]\.?[hH]\.?\b",
    r"\b[nN]\.?[aA]\.?[hH]\.?\b",
    r"\b[iI]\.?[nN]\.?[fF]\.?[oO]\.?\b",
    r"\b(?:you(?:'re| are)|yr)\s+(?:definitely\s+|totally\s+|clearly\s+)?(?:the\s+)?(?:asshole|ah|a-hole)\b",
    r"\bnot\s+(?:the\s+)?(?:asshole|ah|a-hole)\b",
    r"\beveryone\s+sucks\s+here\b",
    r"\bno\s+assholes?\s+here\b",
]
VERDICT_STRIP_RE = re.compile("|".join(VERDICT_STRIP_PATTERNS), flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PUNCT_RE = re.compile(r"[^\w\s]")
WHITESPACE_RE = re.compile(r"\s+")

def clean_text(text: str, strip_verdicts: bool = False) -> str:
    text = str(text)
    if strip_verdicts:
        text = VERDICT_STRIP_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text

df["comments_clean"] = df["top3_comments_raw"].apply(lambda x: clean_text(x, strip_verdicts=True))
df["post_clean"] = (df["title"].fillna("") + " " + df["selftext"].fillna("")).apply(
    lambda x: clean_text(x, strip_verdicts=False)
)

# ==========================================
# 5. STATISTIEKEN VOOR HET VERSLAG & OPSLAAN
# ==========================================
print("\n--- DATASET STATISTIEKEN VOOR VERSLAG ---")
print(f"Totaal aantal behouden posts: {len(df)}")
print(f"Totaal aantal top-level comments in behouden posts: {top_coms['link_id'].isin(df['name']).sum()}")
print("Verdeling van de oordelen:")
print(df["label"].value_counts())
print("\nPercentage verdeling:")
print((df["label"].value_counts(normalize=True) * 100).round(2))

df.to_parquet("aita_cleaned.parquet", index=False)