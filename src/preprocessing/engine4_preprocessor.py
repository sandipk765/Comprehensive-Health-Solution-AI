"""
ENGINE 4 PREPROCESSOR — NLP Free Text Disease Classifier
==========================================================
Dataset: Symptom2Disease.csv (1200 rows × 3 cols)
         Columns: Unnamed: 0, label, text

Logic:
- Clean text: lowercase, remove punctuation, remove stopwords
- TF-IDF Vectorization (max 5000 features, unigrams + bigrams)
- LabelEncoder for disease names
- Output: sparse matrix X and encoded labels y
"""

import os
import sys
import re
import pickle
import string
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import config

# Download NLTK resources (run once)
def download_nltk_resources():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        print("  [E4] Downloading NLTK stopwords...")
        nltk.download("stopwords", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


def load_raw_data():
    print("  [E4] Loading Symptom2Disease.csv...")
    df = pd.read_csv(config.SYMPTOM2DISEASE_CSV)
    # Drop index column if present
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    print(f"  [E4] Shape: {df.shape}")
    print(f"  [E4] Unique diseases: {df[config.E4_LABEL_COL].nunique()}")
    return df


def clean_text(text: str) -> str:
    """
    Full NLP text cleaning pipeline:
    1. Lowercase
    2. Remove punctuation
    3. Remove digits
    4. Remove extra whitespace
    5. Remove English stopwords
    """
    if pd.isna(text):
        return ""

    from nltk.corpus import stopwords
    stop_words = set(stopwords.words("english"))

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", " ", text)

    # 3. Tokenize and remove stopwords
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    return " ".join(tokens)


def clean_all_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text cleaning to the full text column"""
    print("  [E4] Cleaning all text records...")
    df = df.copy()
    df["cleaned_text"] = df[config.E4_TEXT_COL].apply(clean_text)

    # Quality check: print sample
    print(f"\n  [E4] Sample raw text:")
    print(f"        '{df[config.E4_TEXT_COL].iloc[0][:80]}...'")
    print(f"  [E4] Sample cleaned text:")
    print(f"        '{df['cleaned_text'].iloc[0][:80]}...'")
    return df


def check_data_quality(df: pd.DataFrame):
    print(f"\n  [E4] Label distribution:")
    print(df[config.E4_LABEL_COL].value_counts().to_string())
    print(f"\n  [E4] Avg text length (chars): {df[config.E4_TEXT_COL].str.len().mean():.0f}")
    print(f"  [E4] Min text length: {df[config.E4_TEXT_COL].str.len().min()}")
    print(f"  [E4] Max text length: {df[config.E4_TEXT_COL].str.len().max()}")


def vectorize_text(train_texts: pd.Series,
                    test_texts: pd.Series) -> tuple:
    """
    Fit TF-IDF vectorizer on training data.
    Transform both train and test sets.
    Uses unigrams + bigrams for richer feature extraction.
    """
    print(f"\n  [E4] Fitting TF-IDF vectorizer (max_features={config.E4_MAX_FEATURES})...")
    tfidf = TfidfVectorizer(
        max_features=config.E4_MAX_FEATURES,
        ngram_range=(1, 2),       # unigrams + bigrams
        min_df=2,                  # ignore terms appearing < 2 times
        max_df=0.95,               # ignore terms in > 95% of docs
        sublinear_tf=True,         # apply log normalization
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-zA-Z]{3,}\b"  # only alphabetic, min 3 chars
    )

    X_train = tfidf.fit_transform(train_texts)
    X_test  = tfidf.transform(test_texts)

    print(f"  [E4] TF-IDF Train matrix: {X_train.shape}")
    print(f"  [E4] TF-IDF Test matrix: {X_test.shape}")
    print(f"  [E4] Vocabulary size: {len(tfidf.vocabulary_)}")

    return X_train, X_test, tfidf


def preprocess_engine4():
    """
    Full preprocessing pipeline for Engine 4 (NLP).
    Saves processed X, y as pickle files.
    """
    os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)

    print("\n" + "="*55)
    print("  ENGINE 4 PREPROCESSING — NLP Text Classifier")
    print("="*55)

    # 1. Download NLTK
    download_nltk_resources()

    # 2. Load
    df = load_raw_data()

    # 3. Quality check
    check_data_quality(df)

    # 4. Clean text
    df = clean_all_texts(df)

    # 5. Encode target
    le = LabelEncoder()
    y = le.fit_transform(df[config.E4_LABEL_COL])
    print(f"\n  [E4] Diseases to predict: {list(le.classes_)}")

    # 6. Train/test split (before vectorization to avoid leakage)
    X_text_train, X_text_test, y_train, y_test = train_test_split(
        df["cleaned_text"], y,
        test_size=0.2, random_state=42, stratify=y
    )

    # 7. TF-IDF vectorization (fit on train only)
    X_train, X_test, tfidf = vectorize_text(X_text_train, X_text_test)

    # 8. Save
    with open(config.E4_FEATURES_PKL, "wb") as f:
        pickle.dump({
            "X_train": X_train, "X_test": X_test,
            "tfidf": tfidf
        }, f)

    with open(config.E4_LABELS_PKL, "wb") as f:
        pickle.dump({
            "y_train": y_train, "y_test": y_test,
            "label_encoder": le
        }, f)

    print("  [E4] ✅ Saved: engine4_features.pkl, engine4_labels.pkl")
    return X_train, X_test, y_train, y_test, tfidf, le


def preprocess_user_text(raw_text: str, tfidf: TfidfVectorizer):
    """
    Convert a user's free-text symptom description into a TF-IDF feature vector.
    """
    cleaned = clean_text(raw_text)
    return tfidf.transform([cleaned])


if __name__ == "__main__":
    preprocess_engine4()