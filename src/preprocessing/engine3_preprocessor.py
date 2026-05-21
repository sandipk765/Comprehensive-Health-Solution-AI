"""
ENGINE 3 PREPROCESSOR — Weather-based Disease Predictor
=========================================================
Dataset: Weather-related_disease_prediction.csv (5200 rows × 51 cols)

Features:
- Weather: Age, Gender, Temperature (C), Humidity, Wind Speed (km/h)
- Symptoms: 45 binary columns (nausea, joint_pain, fever, cough, etc.)
- Target: prognosis (disease name)

Logic:
- MinMaxScaler on weather + Age columns
- Binary symptom columns pass through as-is
- LabelEncoder on target (prognosis)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import config


def load_raw_data():
    print("  [E3] Loading Weather-related_disease_prediction.csv...")
    df = pd.read_csv(config.WEATHER_CSV)
    print(f"  [E3] Shape: {df.shape}")
    return df


def identify_columns(df: pd.DataFrame) -> tuple[list, list]:
    """Separate weather/continuous columns from binary symptom columns."""
    # Continuous columns to scale
    continuous_cols = ["Age", "Temperature (C)", "Humidity", "Wind Speed (km/h)"]

    # Binary symptom columns (all except continuous, Gender, and target)
    exclude = continuous_cols + ["Gender", config.E3_TARGET_COL]
    binary_cols = [c for c in df.columns if c not in exclude]

    print(f"  [E3] Continuous features: {continuous_cols}")
    print(f"  [E3] Binary symptom features: {len(binary_cols)}")
    return continuous_cols, binary_cols


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Gender: Male=1, Female=0"""
    df = df.copy()
    df["Gender"] = df["Gender"].map({1: 1, 0: 0, "Male": 1, "Female": 0}).fillna(0).astype(int)
    return df


def check_data_quality(df: pd.DataFrame):
    print(f"\n  [E3] Missing values: {df.isnull().sum().sum()}")
    print(f"  [E3] Target distribution (top 10):")
    print(df[config.E3_TARGET_COL].value_counts().head(10).to_string())
    print(f"\n  [E3] Total unique diseases: {df[config.E3_TARGET_COL].nunique()}")


def preprocess_engine3():
    """
    Full preprocessing pipeline for Engine 3.
    Saves processed X, y as pickle files.
    """
    os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)

    print("\n" + "="*55)
    print("  ENGINE 3 PREPROCESSING — Weather Disease Predictor")
    print("="*55)

    # 1. Load
    df = load_raw_data()

    # 2. Quality check
    check_data_quality(df)

    # 3. Handle missing values
    df = df.fillna(0)

    # 4. Encode Gender
    df = encode_gender(df)

    # 5. Identify columns
    continuous_cols, binary_cols = identify_columns(df)

    # 6. Encode target
    le = LabelEncoder()
    y = le.fit_transform(df[config.E3_TARGET_COL])
    print(f"\n  [E3] Target classes: {len(le.classes_)}")

    # 7. Build feature matrix
    all_feature_cols = continuous_cols + ["Gender"] + binary_cols
    X = df[all_feature_cols]

    # 8. Train/test split
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 9. Scale continuous features only (fit on train)
    scaler = MinMaxScaler()
    X_train_cont = scaler.fit_transform(X_train_df[continuous_cols])
    X_test_cont  = scaler.transform(X_test_df[continuous_cols])

    # 10. Combine: scaled continuous + Gender + binary symptoms
    other_cols = ["Gender"] + binary_cols
    X_train_other = X_train_df[other_cols].values
    X_test_other  = X_test_df[other_cols].values

    X_train = np.hstack([X_train_cont, X_train_other])
    X_test  = np.hstack([X_test_cont,  X_test_other])

    print(f"\n  [E3] Final shapes — Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"  [E3] Feature order: {continuous_cols} + Gender + {len(binary_cols)} symptoms")

    # 11. Save
    with open(config.E3_FEATURES_PKL, "wb") as f:
        pickle.dump({
            "X_train": X_train, "X_test": X_test,
            "continuous_cols": continuous_cols,
            "binary_cols": binary_cols,
            "all_feature_cols": all_feature_cols,
            "scaler": scaler
        }, f)

    with open(config.E3_LABELS_PKL, "wb") as f:
        pickle.dump({
            "y_train": y_train, "y_test": y_test,
            "label_encoder": le
        }, f)

    print("  [E3] ✅ Saved: engine3_features.pkl, engine3_labels.pkl")
    return X_train, X_test, y_train, y_test, scaler, le, continuous_cols, binary_cols


def encode_user_input(user_data: dict, scaler: MinMaxScaler,
                       continuous_cols: list, binary_cols: list) -> np.ndarray:
    """
    Convert user's weather + symptom input into feature vector.

    user_data example:
    {
        "Age": 30, "Temperature (C)": 32.5, "Humidity": 0.75,
        "Wind Speed (km/h)": 10.2, "Gender": 1,
        "nausea": 1, "fever": 1, "headache": 1, "cough": 0, ...
    }
    """
    cont_vals = [[user_data.get(col, 0) for col in continuous_cols]]
    cont_scaled = scaler.transform(cont_vals)

    gender_val = [[user_data.get("Gender", 0)]]
    binary_vals = [[user_data.get(col, 0) for col in binary_cols]]

    return np.hstack([cont_scaled, gender_val, binary_vals])


if __name__ == "__main__":
    preprocess_engine3()