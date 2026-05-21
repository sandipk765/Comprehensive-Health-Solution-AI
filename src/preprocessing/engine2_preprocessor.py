"""
ENGINE 2 PREPROCESSOR — Health Risk Predictor
===============================================
Dataset: AI_Health_2026.csv (1000 rows × 15 cols)

Features:
- Numerical: Age, BMI, Heart_Rate, Resting_Heart_Rate, Blood_Oxygen,
             Steps_Per_Day, Sleep_Hours, Stress_Level, Calories_Burned
- Categorical: Gender, Activity_Level, Smoking, Alcohol
- Target: Health_Risk → Low (0), Medium (1), High (2)

Logic:
- StandardScaler on numerical columns
- LabelEncoder on categorical columns
- Encode target: Low=0, Medium=1, High=2
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import config


def load_raw_data():
    print("  [E2] Loading AI_Health_2026.csv...")
    df = pd.read_csv(config.AI_HEALTH_CSV)
    print(f"  [E2] Shape: {df.shape}")
    return df


def check_data_quality(df: pd.DataFrame):
    """Print data quality report"""
    print("\n  [E2] DATA QUALITY CHECK:")
    print(f"        Missing values:\n{df.isnull().sum()}")
    print(f"\n        Target distribution:\n{df[config.E2_TARGET_COL].value_counts()}")
    print(f"\n        Numerical stats:")
    print(df[config.E2_NUMERICAL_COLS].describe().round(2).to_string())


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Label-encode all categorical columns. Returns modified df and encoders dict."""
    encoders = {}
    df = df.copy()
    for col in config.E2_CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"  [E2] Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df, encoders


def scale_numericals(df_train: pd.DataFrame,
                      df_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit scaler on train, transform both train & test to avoid data leakage."""
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(df_train[config.E2_NUMERICAL_COLS])
    X_test_num  = scaler.transform(df_test[config.E2_NUMERICAL_COLS])
    print(f"  [E2] StandardScaler fitted on {X_train_num.shape[1]} numerical features")
    return X_train_num, X_test_num, scaler


def encode_target(df: pd.DataFrame) -> tuple[np.ndarray, LabelEncoder]:
    """Encode Health_Risk: Low=0, Medium=1, High=2"""
    le = LabelEncoder()
    # Force ordering: Low → 0, Medium → 1, High → 2
    le.fit(["Low", "Medium", "High"])
    y = le.transform(df[config.E2_TARGET_COL])
    return y, le


def preprocess_engine2():
    """
    Full preprocessing pipeline for Engine 2.
    Saves processed X, y as pickle files.
    """
    os.makedirs(config.DATA_PROCESSED_DIR, exist_ok=True)

    print("\n" + "="*55)
    print("  ENGINE 2 PREPROCESSING — Health Risk Predictor")
    print("="*55)

    # 1. Load
    df = load_raw_data()

    # 2. Quality check
    check_data_quality(df)

    # 3. Drop User_ID (not a feature)
    df = df.drop(columns=["User_ID"], errors="ignore")

    # 4. Handle missing values (none expected, but be safe)
    df[config.E2_NUMERICAL_COLS] = df[config.E2_NUMERICAL_COLS].fillna(
        df[config.E2_NUMERICAL_COLS].median()
    )
    df[config.E2_CATEGORICAL_COLS] = df[config.E2_CATEGORICAL_COLS].fillna(
        df[config.E2_CATEGORICAL_COLS].mode().iloc[0]
    )

    # 5. Encode categoricals
    df, cat_encoders = encode_categoricals(df)

    # 6. Encode target
    y, target_le = encode_target(df)

    # 7. Build feature matrix
    feature_cols = config.E2_NUMERICAL_COLS + config.E2_CATEGORICAL_COLS
    X = df[feature_cols]

    # 8. Train/test split BEFORE scaling (critical to avoid leakage)
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 9. Scale numericals (fit on train only)
    X_train_num, X_test_num, scaler = scale_numericals(X_train_df, X_test_df)

    # 10. Combine scaled numericals + encoded categoricals
    X_train_cat = X_train_df[config.E2_CATEGORICAL_COLS].values
    X_test_cat  = X_test_df[config.E2_CATEGORICAL_COLS].values

    X_train = np.hstack([X_train_num, X_train_cat])
    X_test  = np.hstack([X_test_num,  X_test_cat])

    print(f"\n  [E2] Final shapes — Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"  [E2] Target distribution:")
    unique, counts = np.unique(y_train, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"        {target_le.inverse_transform([u])[0]}: {c}")

    # 11. Save
    with open(config.E2_FEATURES_PKL, "wb") as f:
        pickle.dump({
            "X_train": X_train, "X_test": X_test,
            "feature_cols": feature_cols,
            "scaler": scaler
        }, f)

    with open(config.E2_LABELS_PKL, "wb") as f:
        pickle.dump({
            "y_train": y_train, "y_test": y_test,
            "label_encoder": target_le,
            "cat_encoders": cat_encoders
        }, f)

    print("  [E2] ✅ Saved: engine2_features.pkl, engine2_labels.pkl")
    return X_train, X_test, y_train, y_test, scaler, cat_encoders, target_le


def encode_user_input(user_data: dict, scaler: StandardScaler,
                       cat_encoders: dict) -> np.ndarray:
    """
    Convert a dict of user inputs into the feature vector for prediction.

    user_data example:
    {
        "Age": 35, "BMI": 24.5, "Heart_Rate": 72, "Resting_Heart_Rate": 68,
        "Blood_Oxygen": 98.0, "Steps_Per_Day": 6000, "Sleep_Hours": 7.0,
        "Stress_Level": 5, "Calories_Burned": 2100,
        "Gender": "Male", "Activity_Level": "Moderate",
        "Smoking": "No", "Alcohol": "No"
    }
    """
    # Numerical features
    num_vals = [[user_data[col] for col in config.E2_NUMERICAL_COLS]]
    num_scaled = scaler.transform(num_vals)

    # Categorical features
    cat_vals = []
    for col in config.E2_CATEGORICAL_COLS:
        le = cat_encoders[col]
        try:
            val = le.transform([user_data[col]])[0]
        except ValueError:
            val = 0  # unknown → default 0
        cat_vals.append(val)

    return np.hstack([num_scaled, [cat_vals]])


if __name__ == "__main__":
    preprocess_engine2()