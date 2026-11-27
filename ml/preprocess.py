"""
=============================================================================
NUVI - Text Preprocessing Module
=============================================================================
Academic Context (AI & Machine Learning Syllabus):
Before machine learning models (like Logistic Regression) can process natural 
language, raw text must undergo "Text Preprocessing" / "Text Normalization".

Why Preprocessing Matters:
1. Normalization: "Open Chrome" and "open  chrome!" should represent the exact
   same semantic instruction. Without normalization, a machine learning model
   would treat capitalized, punctuated, or irregularly-spaced strings as 
   distinct tokens.
2. Noise Reduction: Removing arbitrary punctuation and surplus whitespace
   reduces the vocabulary space and prevents sparse matrix inflation.
3. Leakage Prevention: Detecting and removing exact, filler-equivalent, and
   near-duplicate commands prevents identical paraphrases from leaking across
   train and test partitions.
=============================================================================
"""

import re
import string
from typing import Dict, List, Tuple
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_CONVERSATIONAL_FILLERS = {
    "please", "can", "you", "could", "would", "for", "me", "my",
    "the", "a", "an", "this", "app", "hi", "hey", "hello", "just",
}


def clean_text(text: str) -> str:
    """
    Cleans and normalizes a single string input.

    Steps:
    1. Convert all characters to lowercase (case normalization).
    2. Strip leading and trailing whitespace.
    3. Remove punctuation characters (e.g. '!', '?', ',', '.') while preserving
       alphanumerics and intra-word spaces.
    4. Collapse multiple consecutive whitespace characters into a single space.
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase conversion
    normalized = text.lower().strip()

    # Step 2: Remove punctuation
    # Replace punctuation with spaces to avoid concatenating words (e.g., "report.pdf" -> "report pdf")
    punctuation_pattern = f"[{re.escape(string.punctuation)}]"
    normalized = re.sub(punctuation_pattern, " ", normalized)

    # Step 3: Collapse redundant whitespaces into a single space
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return normalized


def strip_fillers(text: str) -> str:
    """Removes conversational filler words after cleaning to detect paraphrase duplicates."""
    cleaned = clean_text(text)
    tokens = [tok for tok in cleaned.split() if tok not in _CONVERSATIONAL_FILLERS]
    return " ".join(tokens) if tokens else cleaned


def extract_template_group(text: str) -> str:
    """
    Maps a command to its structural template signature by normalizing entity slots
    (filenames, app names, workspace subjects, concept tails) so StratifiedGroupKFold
    can prevent template-level leakage across folds.
    """
    s = clean_text(text)
    s = re.sub(r"\b\w+\s+(txt|pdf|csv|py|md|js|css|sql|yaml|docx|pptx|html|json|zip)\b", "<FILE>", s)
    s = re.sub(r"\b(what is|explain|how does|difference between|who|why)\b.*", r"\1 <TOPIC>", s)
    s = re.sub(r"\b(open|launch|start|run)\s+.*\b(workspace|environment)\b", r"\1 <WS>", s)
    s = re.sub(r"\b(open|launch|start|run)\s+.*", r"\1 <APP>", s)
    s = re.sub(
        r"\b(create|make|generate)\s+(a\s+)?(new\s+)?(empty\s+|blank\s+|text\s+|python\s+|markdown\s+)?(file|document).*",
        r"\1 <NEWFILE>",
        s,
    )
    s = re.sub(r"\b(find|search for|locate|look for|where is)\s+.*", r"\1 <TARGET>", s)
    return s


def inspect_dataset_duplicates(
    df: pd.DataFrame,
    text_column: str = "command",
    label_column: str = "intent",
    similarity_threshold: float = 0.70,
) -> Dict[str, object]:
    """
    Inspects a command-intent DataFrame for missing values, exact duplicates,
    filler-equivalent duplicates, and high-similarity near-duplicate pairs.
    """
    working = df[[text_column, label_column]].copy()
    missing_rows = int(working.isnull().any(axis=1).sum())
    working = working.dropna(subset=[text_column, label_column]).reset_index(drop=True)

    raw_exact_dups = int(working.duplicated(subset=[text_column]).sum())
    working["_clean"] = working[text_column].astype(str).apply(clean_text)
    working = working[working["_clean"] != ""].reset_index(drop=True)

    clean_exact_dups = int(working.duplicated(subset=["_clean"]).sum())
    dedup_clean = working.drop_duplicates(subset=["_clean"]).reset_index(drop=True)

    dedup_clean["_core"] = dedup_clean["_clean"].apply(strip_fillers)
    filler_dup_mask = dedup_clean.duplicated(subset=["_core"], keep=False)
    filler_dup_pairs: List[Tuple[str, str, str]] = [
        (str(row[label_column]), str(row[text_column]), str(row["_core"]))
        for _, row in dedup_clean[filler_dup_mask].sort_values("_core").iterrows()
    ]
    filler_dup_count = int(dedup_clean.duplicated(subset=["_core"]).sum())

    dedup_core = dedup_clean.drop_duplicates(subset=["_core"]).reset_index(drop=True)
    similar_pairs: List[Tuple[float, str, str, str, str]] = []
    if len(dedup_core) > 1:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        sim_matrix = cosine_similarity(vec.fit_transform(dedup_core["_clean"]))
        for i in range(len(dedup_core)):
            for j in range(i + 1, len(dedup_core)):
                score = float(sim_matrix[i, j])
                if score >= similarity_threshold:
                    similar_pairs.append((
                        score,
                        str(dedup_core.loc[i, label_column]),
                        str(dedup_core.loc[i, text_column]),
                        str(dedup_core.loc[j, label_column]),
                        str(dedup_core.loc[j, text_column]),
                    ))
        similar_pairs.sort(reverse=True)

    return {
        "raw_rows": len(df),
        "missing_rows": missing_rows,
        "raw_exact_duplicates": raw_exact_dups,
        "clean_exact_duplicates": clean_exact_dups,
        "filler_equivalent_duplicates": filler_dup_count,
        "filler_duplicate_examples": filler_dup_pairs,
        "near_duplicate_pairs": similar_pairs,
    }


def preprocess_dataset(
    df: pd.DataFrame,
    text_column: str = "command",
    label_column: str = "intent",
    remove_near_duplicates: bool = True,
    similarity_threshold: float = 0.70,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Preprocesses a pandas DataFrame containing text commands and labels.

    Steps:
    1. Drop rows with missing values in text or label columns.
    2. Apply text normalization (clean_text) across all commands.
    3. Drop empty strings generated by cleaning.
    4. Remove exact normalized duplicates, filler-equivalent duplicates, and
       (when enabled) same-intent near-duplicates to prevent data leakage.
    """
    clean_df = df[[text_column, label_column]].copy()
    clean_df = clean_df.dropna(subset=[text_column, label_column])

    clean_df[text_column] = clean_df[text_column].astype(str).apply(clean_text)
    clean_df = clean_df[clean_df[text_column] != ""].reset_index(drop=True)

    before_exact = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=[text_column]).reset_index(drop=True)
    dropped_exact = before_exact - len(clean_df)

    dropped_filler = 0
    dropped_similar = 0

    if remove_near_duplicates and len(clean_df) > 1:
        clean_df["_core"] = clean_df[text_column].apply(strip_fillers)
        before_filler = len(clean_df)
        clean_df = clean_df.drop_duplicates(subset=["_core"]).reset_index(drop=True)
        dropped_filler = before_filler - len(clean_df)
        clean_df = clean_df.drop(columns=["_core"])

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        sim_matrix = cosine_similarity(vec.fit_transform(clean_df[text_column]))
        to_drop = set()
        for i in range(len(clean_df)):
            if i in to_drop:
                continue
            for j in range(i + 1, len(clean_df)):
                if j in to_drop:
                    continue
                if (
                    sim_matrix[i, j] >= similarity_threshold
                    and clean_df.loc[i, label_column] == clean_df.loc[j, label_column]
                ):
                    to_drop.add(j)
        if to_drop:
            dropped_similar = len(to_drop)
            clean_df = clean_df.drop(index=list(to_drop)).reset_index(drop=True)

    if verbose and (dropped_exact or dropped_filler or dropped_similar):
        print(
            "[Preprocessing] Deduplication summary -> "
            f"exact: {dropped_exact}, filler-equivalent: {dropped_filler}, "
            f"near-duplicate (sim >= {similarity_threshold:.2f}): {dropped_similar}"
        )

    return clean_df.reset_index(drop=True)
