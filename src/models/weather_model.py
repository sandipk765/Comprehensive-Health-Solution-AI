"""
Engine 3 — Weather Disease Predictor
======================================
Algorithm : LightGBM (fallback: RandomForest)
Data      : data/processed/e3_features.pkl + e3_labels.pkl
Output    : data/models/e3_lgbm_model.pkl + e3_meta.pkl

Run standalone: python src/models/weather_model.py
"""
import os, sys, pickle, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier


def train(verbose: bool = True) -> tuple:
    if verbose:
        print("\n" + "═"*55)
        print("  ENGINE 3 — Weather Disease Predictor (LightGBM)")
        print("═"*55)

    for path in [config.E3_FEATURES, config.E3_LABELS]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Not found: {path}\n"
                f"Run: python notebooks/03_preprocessing.py")

    with open(config.E3_FEATURES, "rb") as f: feat = pickle.load(f)
    with open(config.E3_LABELS,   "rb") as f: lbl  = pickle.load(f)

    X_train, X_test = feat["X_train"], feat["X_test"]
    y_train, y_test = lbl["y_train"],  lbl["y_test"]
    le              = lbl["label_encoder"]

    if verbose:
        print(f"\n  Train  : {X_train.shape}")
        print(f"  Test   : {X_test.shape}")
        print(f"  Classes: {len(le.classes_)} diseases")

    t0 = time.time()
    try:
        import lightgbm as lgb
        algo  = "LightGBM"
        if verbose: print(f"\n  Training LightGBM (300 trees, lr=0.05, num_leaves=63)...")
        model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=8, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42, n_jobs=-1, verbose=-1
        )
    except ImportError:
        algo  = "RandomForest"
        if verbose: print(f"\n  LightGBM not found → RandomForestClassifier")
        model = RandomForestClassifier(
            n_estimators=200, max_depth=15,
            class_weight="balanced", random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    if verbose:
        print(f"\n  Accuracy ({algo}): {acc*100:.2f}%")
        print(f"  Time: {time.time()-t0:.1f}s")
        print(classification_report(
            y_test, y_pred,
            target_names=[str(c) for c in le.classes_],
            zero_division=0, digits=3))

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.E3_MODEL, "wb") as f: pickle.dump(model, f)
    with open(config.E3_META,  "wb") as f:
        pickle.dump({
            "label_encoder":   le,
            "scaler":          feat["scaler"],
            "continuous_cols": feat["continuous_cols"],
            "binary_cols":     feat["binary_cols"]
        }, f)

    if verbose:
        print(f"\n  ✅  Model → {config.E3_MODEL}")
        print(f"  ✅  Meta  → {config.E3_META}")

    return model, acc


def predict(weather_data: dict, model=None, meta=None) -> dict:
    """
    Predict disease from weather + symptom data.
    weather_data keys: Age, Temperature (C), Humidity, Wind Speed (km/h),
                       Gender (0/1), + any binary symptom columns
    """
    if model is None:
        with open(config.E3_MODEL, "rb") as f: model = pickle.load(f)
    if meta is None:
        with open(config.E3_META,  "rb") as f: meta  = pickle.load(f)

    le       = meta["label_encoder"]
    scaler   = meta["scaler"]
    cont_c   = meta["continuous_cols"]
    bin_c    = meta["binary_cols"]

    temp   = weather_data.get("Temperature (C)", 25)
    hum    = weather_data.get("Humidity", 0.6)
    wind   = weather_data.get("Wind Speed (km/h)", 10)
    heat   = temp * hum
    wchill = temp - wind * 0.1

    cont_map = {
        "Age": weather_data.get("Age", 30),
        "Temperature (C)": temp,
        "Humidity": hum,
        "Wind Speed (km/h)": wind,
        "HeatIndex": heat,
        "WindChill": wchill
    }
    cont_vals  = [[cont_map.get(c, 0) for c in cont_c]]
    cont_sc    = scaler.transform(cont_vals)
    gender_val = [[weather_data.get("Gender", 0)]]
    bin_vals   = [[weather_data.get(b, 0) for b in bin_c]]
    X = np.hstack([cont_sc, gender_val, bin_vals])

    pred    = model.predict(X)[0]
    disease = le.inverse_transform([pred])[0]
    top3    = None
    if hasattr(model, "predict_proba"):
        proba  = model.predict_proba(X)[0]
        top3i  = np.argsort(proba)[-3:][::-1]
        top3   = [{"disease": le.classes_[i],
                   "confidence": round(float(proba[i])*100,2)} for i in top3i]
    return {"predicted_disease": disease, "top3": top3}


if __name__ == "__main__":
    model, acc = train()
    print(f"\n  Quick test:")
    r = predict({
        "Age": 30, "Temperature (C)": 35.0, "Humidity": 0.80,
        "Wind Speed (km/h)": 5.0, "Gender": 1,
        "nausea": 1, "high_fever": 1, "headache": 1
    })
    print(f"  Predicted disease: {r['predicted_disease']}")
    print(f"  Top 3: {r['top3']}")