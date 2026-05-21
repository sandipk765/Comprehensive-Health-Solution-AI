"""
ENGINE 1 PREPROCESSOR — Symptom → Disease Predictor
====================================================
Dataset: dataset.csv (4920 rows × 18 cols)
         Symptom-severity.csv (133 rows)

Logic:
- Wide-format symptoms (Symptom_1...Symptom_17) → melted long-format
- Binary encode all 133 known symptoms as feature columns
- Severity-weight each symptom using Symptom-severity.csv
- Output: X (feature matrix) and y (disease labels)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import config


def load_raw_data():
    """Load dataset.csv and Symptom-severity.csv"""
    print("  [E1] Loading raw datasets...")
    df = pd.read_csv(config.DATASET_CSV)
    severity_df = pd.read_csv(config.SYMPTOM_SEVERITY)
    print(f"  [E1] dataset.csv: {df.shape}")
    print(f"  [E1] Symptom-severity.csv: {severity_df.shape}")
    return df, severity_df


def clean_symptom_name(name: str) -> str:
    """Normalize symptom strings: strip spaces, lowercase, replace spaces with underscores"""
    if pd.isna(name):
        return None
    return str(name).strip().lower().replace(" ", "_")


def build_severity_map(severity_df: pd.DataFrame) -> dict:
    """Build {symptom_name: weight} dictionary from severity CSV"""
    severity_map = {}
    for _, row in severity_df.iterrows():
        symptom = clean_symptom_name(row["Symptom"])
        weight = int(row["weight"])
        if symptom:
            severity_map[symptom] = weight
    print(f"  [E1] Severity map built: {len(severity_map)} symptoms")
    return severity_map


def get_all_symptoms(df: pd.DataFrame) -> list:
    """Extract sorted list of all unique symptom names from dataset"""
    symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]
    all_symptoms = set()
    for col in symptom_cols:
        vals = df[col].dropna().apply(clean_symptom_name)
        all_symptoms.update(vals.dropna())
    all_symptoms.discard(None)
    return sorted(list(all_symptoms))


def encode_to_binary_matrix(df: pd.DataFrame, all_symptoms: list) -> pd.DataFrame:
    """
    Convert wide-format symptom columns into a binary feature matrix.
    Each row = patient record.
    Each column = one symptom (0 or 1).
    """
    print(f"  [E1] Encoding {len(all_symptoms)} symptoms into binary matrix...")
    symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]

    # Build binary matrix
    binary_rows = []
    for _, row in df.iterrows():
        patient_symptoms = set()
        for col in symptom_cols:
            val = clean_symptom_name(row[col])
            if val:
                patient_symptoms.add(val)
        binary_row = {s: (1 if s in patient_symptoms else 0) for s in all_symptoms}
        binary_rows.append(binary_row)

    binary_df = pd.DataFrame(binary_rows, columns=all_symptoms)
    return binary_df


def apply_severity_weights(binary_df: pd.DataFrame, severity_map: dict) -> pd.DataFrame:
    """
    Multiply binary features by severity weights.
    Symptoms with weight > 1 get amplified signal.
    """
    print("  [E1] Applying severity weights...")
    weighted_df = binary_df.copy()
    for col in weighted_df.columns:
        weight = severity_map.get(col, 1)  # default weight = 1
        weighted_df[col] = weighted_df[col] * weight
    return weighted_df


def preprocess_engine1():
    """
    Full preprocessing pipeline for Engine 1.
    Saves processed X, y as pickle files.
    Returns: X_train, X_test, y_train, y_test, all_symptoms, label_encoder
    """
    os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)

    print("\n" + "="*55)
    print("  ENGINE 1 PREPROCESSING — Symptom Checker")
    print("="*55)

    # 1. Load data
    df, severity_df = load_raw_data()

    # 2. Severity map
    severity_map = build_severity_map(severity_df)

    # 3. Get all unique symptoms
    all_symptoms = get_all_symptoms(df)
    print(f"  [E1] Total unique symptoms found: {len(all_symptoms)}")

    # 4. Binary encode
    X = encode_to_binary_matrix(df, all_symptoms)

    # 5. Apply severity weights
    X = apply_severity_weights(X, severity_map)

    # 6. Target encoding
    le = LabelEncoder()
    y = le.fit_transform(df["Disease"].str.strip())
    print(f"  [E1] Classes (diseases): {len(le.classes_)}")

    # 7. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  [E1] Train: {X_train.shape} | Test: {X_test.shape}")

    # 8. Save processed data
    with open(config.E1_FEATURES_PKL, "wb") as f:
        pickle.dump({
            "X_train": X_train, "X_test": X_test,
            "all_symptoms": all_symptoms,
            "severity_map": severity_map
        }, f)

    with open(config.E1_LABELS_PKL, "wb") as f:
        pickle.dump({
            "y_train": y_train, "y_test": y_test,
            "label_encoder": le
        }, f)

    print("  [E1] ✅ Saved: engine1_features.pkl, engine1_labels.pkl")

    # 9. Summary stats
    print("\n  [E1] DATA QUALITY SUMMARY:")
    print(f"        Total records       : {len(df)}")
    print(f"        Unique diseases      : {df['Disease'].nunique()}")
    print(f"        Unique symptoms      : {len(all_symptoms)}")
    print(f"        Feature matrix shape : {X.shape}")
    print(f"        Missing values in X  : {X.isnull().sum().sum()}")
    print(f"        Class balance (top 5):")
    counts = pd.Series(le.inverse_transform(y)).value_counts().head(5)
    for disease, count in counts.items():
        print(f"          {disease}: {count}")

    return X_train, X_test, y_train, y_test, all_symptoms, le, severity_map


def encode_user_symptoms(user_symptoms: list, all_symptoms: list,
                          severity_map: dict) -> np.ndarray:
    """
    Convert a list of symptom strings (from user input)
    into the same binary feature vector used for training.
    """
    cleaned = [clean_symptom_name(s) for s in user_symptoms]
    row = {}
    for sym in all_symptoms:
        if sym in cleaned:
            row[sym] = severity_map.get(sym, 1)
        else:
            row[sym] = 0
    return np.array([list(row.values())])


if __name__ == "__main__":
    preprocess_engine1()