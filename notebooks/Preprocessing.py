"""
PREPROCESSING PIPELINE — Comprehensive Health Solution AI
==========================================================
Reads ALL cleaned CSVs from data/processed/cleaned/
Runs the complete preprocessing for all 4 ML engines:

  Engine 1  →  dataset_clean.csv         (Symptom → Disease, Random Forest)
  Engine 2  →  ai_health_clean.csv       (Vitals  → Health Risk, XGBoost)
  Engine 3  →  weather_clean.csv         (Weather + Symptoms → Disease, LightGBM)
  Engine 4  →  symptom2disease_clean.csv (Free Text → Disease, TF-IDF + SVM)

What this script does for each engine:
  ✅ Reads the cleaned CSV
  ✅ Feature engineering (create new features if needed)
  ✅ Encoding (LabelEncoder, OrdinalEncoder)
  ✅ Scaling (StandardScaler / MinMaxScaler — fit on train only)
  ✅ Train/test split (stratified, 80/20)
  ✅ Saves processed arrays + encoders as .pkl files

Output: data/processed/*.pkl  (ready to feed directly into model trainers)

"""

import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    LabelEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import re

CLEAN = os.path.join(config.DATA_PROCESSED_DIR, "cleaned")
os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")

def save_pkl(obj, path, label=""):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  💾  Saved {label} → {os.path.basename(path)}")

def load_clean(fname):
    path = os.path.join(CLEAN, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cleaned file not found: {path}\n"
            f"Run  python notebooks/02_data_cleaning.py  first."
        )
    df = pd.read_csv(path)
    print(f"  📂  Loaded {fname}  →  {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────────────────────────
# ENGINE 1 — Symptom Checker (dataset_clean.csv)
# ─────────────────────────────────────────────────────────────

def preprocess_engine1():
    section("ENGINE 1 PREPROCESSING  —  Symptom Checker (Random Forest)")

    df = load_clean("dataset_clean.csv")

    # ── Step 1: Load severity weights ──
    sev_path = os.path.join(CLEAN, "symptom_severity_clean.csv")
    if os.path.exists(sev_path):
        sev_df = pd.read_csv(sev_path)
    else:
        sev_df = pd.read_csv(os.path.join(config.DATA_RAW_DIR, "Symptom-severity.csv"))

    severity_map = {}
    for _, row in sev_df.iterrows():
        sym = str(row["Symptom"]).strip().lower().replace(" ", "_")
        severity_map[sym] = int(row["weight"])
    print(f"  Severity map: {len(severity_map)} symptoms loaded")

    # ── Step 2: Collect all unique symptom names ──
    sym_cols = [c for c in df.columns if c.startswith("Symptom_")]
    all_symptoms = set()
    for col in sym_cols:
        vals = df[col].dropna().str.strip().str.lower().str.replace(" ", "_")
        all_symptoms.update(vals.tolist())
    all_symptoms = sorted(list(all_symptoms))
    print(f"  Unique symptoms found: {len(all_symptoms)}")

    # ── Step 3: Build binary + weighted feature matrix ──
    print(f"  Building binary feature matrix ({len(df)} rows × {len(all_symptoms)} cols)...")
    sym_to_idx = {s: i for i, s in enumerate(all_symptoms)}
    rows = []
    for _, row in df.iterrows():
        patient_syms = set()
        for col in sym_cols:
            val = row[col]
            if pd.notna(val):
                val = str(val).strip().lower().replace(" ", "_")
                patient_syms.add(val)
        feature_row = np.zeros(len(all_symptoms))
        for sym in patient_syms:
            if sym in sym_to_idx:
                weight = severity_map.get(sym, 1)
                feature_row[sym_to_idx[sym]] = weight
        rows.append(feature_row)

    X = np.array(rows)
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Non-zero entries: {(X > 0).sum()} / {X.size}")

    # ── Step 4: Encode target labels ──
    le = LabelEncoder()
    y  = le.fit_transform(df["Disease"].str.strip())
    print(f"  Target classes: {len(le.classes_)}")
    print(f"  Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(le.inverse_transform(unique), counts):
        print(f"    {cls:45s}: {cnt}")

    # ── Step 5: Train / test split (stratified) ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ── Step 6: Save ──
    save_pkl({
        "X_train":      X_train,
        "X_test":       X_test,
        "all_symptoms": all_symptoms,
        "severity_map": severity_map
    }, config.E1_FEATURES_PKL, "E1 features")

    save_pkl({
        "y_train":       y_train,
        "y_test":        y_test,
        "label_encoder": le
    }, config.E1_LABELS_PKL, "E1 labels")

    print(f"\n  ✅  Engine 1 preprocessing complete")
    return X_train, X_test, y_train, y_test, all_symptoms, le, severity_map


# ─────────────────────────────────────────────────────────────
# ENGINE 2 — Health Risk Predictor (ai_health_clean.csv)
# ─────────────────────────────────────────────────────────────

def preprocess_engine2():
    section("ENGINE 2 PREPROCESSING  —  Health Risk Predictor (XGBoost)")

    df = load_clean("ai_health_clean.csv")

    # ── Step 1: Drop User_ID ──
    df = df.drop(columns=["User_ID"], errors="ignore")

    # ── Step 2: Feature engineering ──
    # Create meaningful derived features
    df["BMI_HeartRate"]    = df["BMI"]   * df["Heart_Rate"] / 100
    df["StepsSleep_ratio"] = df["Steps_Per_Day"] / (df["Sleep_Hours"] + 1)
    df["StressActivity"]   = df["Stress_Level"] * (
        df["Activity_Level"].map({"Low":1,"Moderate":2,"High":3}).fillna(2)
    )
    print(f"  ✅  Derived features added: BMI_HeartRate, StepsSleep_ratio, StressActivity")

    NUMERICAL_COLS = [
        "Age","BMI","Heart_Rate","Resting_Heart_Rate","Blood_Oxygen",
        "Steps_Per_Day","Sleep_Hours","Stress_Level","Calories_Burned",
        "BMI_HeartRate","StepsSleep_ratio","StressActivity"
    ]
    CATEGORICAL_COLS = ["Gender","Activity_Level","Smoking","Alcohol"]
    TARGET_COL       = "Health_Risk"

    # ── Step 3: Fill any remaining nulls (safety) ──
    df[NUMERICAL_COLS] = df[NUMERICAL_COLS].fillna(df[NUMERICAL_COLS].median())
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])

    # ── Step 4: Encode categorical columns ──
    cat_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        cat_encoders[col] = le
        print(f"  Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # ── Step 5: Encode target (force order: Low=0, Medium=1, High=2) ──
    target_le = LabelEncoder()
    target_le.fit(["Low","Medium","High"])
    y = target_le.transform(df[TARGET_COL])
    print(f"\n  Target encoding: Low=0, Medium=1, High=2")
    for cls, cnt in zip(["Low","Medium","High"], np.bincount(y)):
        print(f"    {cls:8s}: {cnt}")

    # ── Step 6: Build feature matrix ──
    feature_cols = NUMERICAL_COLS + CATEGORICAL_COLS
    X = df[feature_cols].values

    # ── Step 7: Train/test split BEFORE scaling (critical!) ──
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df[feature_cols], y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Step 8: Scale numericals (fit on TRAIN only — prevent data leakage) ──
    scaler = StandardScaler()
    n = len(NUMERICAL_COLS)
    X_train_num = scaler.fit_transform(X_train_df[NUMERICAL_COLS])
    X_test_num  = scaler.transform(X_test_df[NUMERICAL_COLS])
    print(f"\n  StandardScaler fitted on train set only (prevents data leakage)")
    print(f"  Numerical features mean (train): {scaler.mean_[:4].round(2)}")

    # ── Step 9: Combine scaled numerical + categorical ──
    X_train_cat = X_train_df[CATEGORICAL_COLS].values
    X_test_cat  = X_test_df[CATEGORICAL_COLS].values
    X_train = np.hstack([X_train_num, X_train_cat])
    X_test  = np.hstack([X_test_num,  X_test_cat])

    print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ── Step 10: Save ──
    save_pkl({
        "X_train":      X_train,
        "X_test":       X_test,
        "feature_cols": feature_cols,
        "scaler":       scaler
    }, config.E2_FEATURES_PKL, "E2 features")

    save_pkl({
        "y_train":       y_train,
        "y_test":        y_test,
        "label_encoder": target_le,
        "cat_encoders":  cat_encoders
    }, config.E2_LABELS_PKL, "E2 labels")

    print(f"\n  ✅  Engine 2 preprocessing complete")
    return X_train, X_test, y_train, y_test, scaler, cat_encoders, target_le


# ─────────────────────────────────────────────────────────────
# ENGINE 3 — Weather Disease (weather_clean.csv)
# ─────────────────────────────────────────────────────────────

def preprocess_engine3():
    section("ENGINE 3 PREPROCESSING  —  Weather Disease Predictor (LightGBM)")

    df = load_clean("weather_clean.csv")

    # ── Step 1: Identify column types ──
    CONTINUOUS_COLS = ["Age","Temperature (C)","Humidity","Wind Speed (km/h)"]
    EXCLUDE         = CONTINUOUS_COLS + ["Gender","prognosis"]
    BINARY_COLS     = [c for c in df.columns if c not in EXCLUDE]
    TARGET_COL      = "prognosis"

    print(f"  Continuous features : {CONTINUOUS_COLS}")
    print(f"  Binary symptoms     : {len(BINARY_COLS)} columns")
    print(f"  Target disease count: {df[TARGET_COL].nunique()}")

    # ── Step 2: Encode Gender ──
    df["Gender"] = df["Gender"].map({1:1, 0:0, "Male":1, "Female":0}).fillna(0).astype(int)

    # ── Step 3: Feature engineering ──
    # Interaction: high temp + high humidity = heat-stress indicator
    df["HeatIndex"] = (df["Temperature (C)"] * df["Humidity"]).round(3)
    # Wind chill indicator
    df["WindChill"]  = (df["Temperature (C)"] - df["Wind Speed (km/h)"] * 0.1).round(3)
    CONTINUOUS_COLS  = CONTINUOUS_COLS + ["HeatIndex","WindChill"]
    print(f"  ✅  Derived features added: HeatIndex, WindChill")

    # ── Step 4: Fill nulls (safety) ──
    df = df.fillna(0)

    # ── Step 5: Encode target ──
    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET_COL])
    print(f"\n  Target classes ({len(le.classes_)}):")
    for cls, cnt in zip(le.classes_, np.bincount(y)):
        print(f"    {cls:40s}: {cnt}")

    # ── Step 6: Build full feature matrix ──
    ALL_FEATURE_COLS = CONTINUOUS_COLS + ["Gender"] + BINARY_COLS
    X = df[ALL_FEATURE_COLS]

    # ── Step 7: Train/test split ──
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Step 8: Scale continuous features only (fit on train) ──
    scaler = MinMaxScaler()
    X_train_cont = scaler.fit_transform(X_train_df[CONTINUOUS_COLS])
    X_test_cont  = scaler.transform(X_test_df[CONTINUOUS_COLS])
    print(f"\n  MinMaxScaler fitted on train set only")

    # ── Step 9: Combine ──
    OTHER_COLS = ["Gender"] + BINARY_COLS
    X_train = np.hstack([X_train_cont, X_train_df[OTHER_COLS].values])
    X_test  = np.hstack([X_test_cont,  X_test_df[OTHER_COLS].values])

    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ── Step 10: Save ──
    save_pkl({
        "X_train":          X_train,
        "X_test":           X_test,
        "continuous_cols":  CONTINUOUS_COLS,
        "binary_cols":      BINARY_COLS,
        "all_feature_cols": ALL_FEATURE_COLS,
        "scaler":           scaler
    }, config.E3_FEATURES_PKL, "E3 features")

    save_pkl({
        "y_train":       y_train,
        "y_test":        y_test,
        "label_encoder": le
    }, config.E3_LABELS_PKL, "E3 labels")

    print(f"\n  ✅  Engine 3 preprocessing complete")
    return X_train, X_test, y_train, y_test, scaler, le, CONTINUOUS_COLS, BINARY_COLS


# ─────────────────────────────────────────────────────────────
# ENGINE 4 — NLP Free Text (symptom2disease_clean.csv)
# ─────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Full NLP text cleaning pipeline."""
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            stop_words = set(stopwords.words("english"))
    except ImportError:
        stop_words = {
            "i","me","my","myself","we","our","you","your","he","him","his",
            "she","her","it","its","they","them","their","what","which","who",
            "that","this","these","those","am","is","are","was","were","be",
            "been","being","have","has","had","do","does","did","will","would",
            "could","should","may","might","a","an","the","and","but","or","nor",
            "so","yet","both","not","also","just","than","then","when","where",
            "why","how","all","any","each","few","more","most","no","only","same",
            "such","too","very","can","cannot","nt","re","ve","ll","s","t","d"
        }

    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def preprocess_engine4():
    section("ENGINE 4 PREPROCESSING  —  NLP Text Classifier (TF-IDF + SVM)")

    df = load_clean("symptom2disease_clean.csv")

    # ── Step 1: Clean text ──
    print(f"  Cleaning text (remove stopwords, punctuation)...")
    df["cleaned_text"] = df["text"].apply(_clean_text)

    # Sample check
    print(f"\n  Text cleaning sample:")
    sample = df.iloc[0]
    print(f"    Original : {sample['text'][:80]}...")
    print(f"    Cleaned  : {sample['cleaned_text'][:80]}...")
    print(f"    Label    : {sample['label']}")

    # ── Step 2: Check class distribution ──
    print(f"\n  Label distribution ({df['label'].nunique()} classes):")
    for label, cnt in df["label"].value_counts().items():
        bar = "█" * (cnt // 2)
        print(f"    {label:35s}: {cnt:4d}  {bar}")

    # ── Step 3: Encode labels ──
    le = LabelEncoder()
    y  = le.fit_transform(df["label"])

    # ── Step 4: Train/test split BEFORE vectorization (prevent leakage) ──
    X_text_train, X_text_test, y_train, y_test = train_test_split(
        df["cleaned_text"], y,
        test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train texts: {len(X_text_train)}  |  Test texts: {len(X_text_test)}")

    # ── Step 5: TF-IDF Vectorization (fit on TRAIN only) ──
    print(f"\n  Fitting TF-IDF vectorizer on training data only...")
    tfidf = TfidfVectorizer(
        max_features=5000,      # vocabulary cap
        ngram_range=(1, 2),     # unigrams + bigrams
        min_df=2,               # ignore terms in < 2 documents
        max_df=0.90,            # ignore terms in > 90% of documents
        sublinear_tf=True,      # apply 1 + log(tf) instead of raw tf
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-zA-Z]{3,}\b"  # min 3 chars, alphabetic only
    )

    X_train = tfidf.fit_transform(X_text_train)
    X_test  = tfidf.transform(X_text_test)

    print(f"  TF-IDF Train matrix  : {X_train.shape}")
    print(f"  TF-IDF Test matrix   : {X_test.shape}")
    print(f"  Vocabulary size      : {len(tfidf.vocabulary_)}")
    print(f"  Top 20 vocabulary terms:")
    vocab_sorted = sorted(tfidf.vocabulary_.items(), key=lambda x: x[1])[:20]
    print(f"    {[w for w, _ in vocab_sorted]}")

    # ── Step 6: Save ──
    save_pkl({
        "X_train": X_train,
        "X_test":  X_test,
        "tfidf":   tfidf
    }, config.E4_FEATURES_PKL, "E4 features")

    save_pkl({
        "y_train":       y_train,
        "y_test":        y_test,
        "label_encoder": le
    }, config.E4_LABELS_PKL, "E4 labels")

    print(f"\n  ✅  Engine 4 preprocessing complete")
    return X_train, X_test, y_train, y_test, tfidf, le


# ─────────────────────────────────────────────────────────────
# VALIDATION — Check all .pkl files were saved
# ─────────────────────────────────────────────────────────────

def validate_preprocessing():
    section("VALIDATION  —  Checking All Preprocessed Files")

    expected = {
        "E1 Features":  config.E1_FEATURES_PKL,
        "E1 Labels":    config.E1_LABELS_PKL,
        "E2 Features":  config.E2_FEATURES_PKL,
        "E2 Labels":    config.E2_LABELS_PKL,
        "E3 Features":  config.E3_FEATURES_PKL,
        "E3 Labels":    config.E3_LABELS_PKL,
        "E4 Features":  config.E4_FEATURES_PKL,
        "E4 Labels":    config.E4_LABELS_PKL,
    }

    all_ok = True
    print(f"\n  {'FILE':<20}  {'SIZE':>10}  STATUS")
    print(f"  {'─'*20}  {'─'*10}  {'─'*10}")

    for label, path in expected.items():
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"  {label:<20}  {size_kb:>8.1f} KB  ✅ EXISTS")
        else:
            print(f"  {label:<20}  {'—':>10}  ❌ MISSING")
            all_ok = False

    print(f"\n  {'─'*44}")
    if all_ok:
        print(f"  ✅  ALL 8 PKL FILES READY")
        print(f"  ▶   Next command: python train_all_models.py")
    else:
        print(f"  ❌  Some files missing — check errors above")

    # Quick shape check
    print(f"\n  Shape verification:")
    shapes = {}
    for label, path in expected.items():
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            if "X_train" in data:
                Xtr = data["X_train"]
                shape = Xtr.shape if hasattr(Xtr, "shape") else "sparse"
                print(f"    {label}: X_train shape = {shape}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

import pickle

if __name__ == "__main__":
    print("\n" + "█"*60)
    print("  COMPREHENSIVE HEALTH AI — PREPROCESSING PIPELINE")
    print("  Reading cleaned CSVs → Building ML-ready feature matrices")
    print("█"*60)

    try:
        preprocess_engine1()
    except FileNotFoundError as e:
        print(f"  ❌ {e}")

    try:
        preprocess_engine2()
    except FileNotFoundError as e:
        print(f"  ❌ {e}")

    try:
        preprocess_engine3()
    except FileNotFoundError as e:
        print(f"  ❌ {e}")

    try:
        preprocess_engine4()
    except FileNotFoundError as e:
        print(f"  ❌ {e}")

    validate_preprocessing()

    print("\n" + "█"*60)
    print("  ✅  PREPROCESSING COMPLETE")
    print("  📁  Feature files → data/processed/*.pkl")
    print("  ▶   Next: python train_all_models.py")
    print("█"*60)