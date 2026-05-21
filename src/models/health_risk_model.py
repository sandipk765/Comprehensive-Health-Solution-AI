"""
Engine 2 — Health Risk Predictor
==================================
Algorithm : XGBoost (fallback: GradientBoosting)
Data      : data/processed/e2_features.pkl + e2_labels.pkl
Output    : data/models/e2_xgb_model.pkl + e2_meta.pkl

Run standalone: python src/models/health_risk_model.py
"""
import os, sys, pickle, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import GradientBoostingClassifier


def train(verbose: bool = True) -> tuple:
    if verbose:
        print("\n" + "═"*55)
        print("  ENGINE 2 — Health Risk Predictor (XGBoost)")
        print("═"*55)

    for path in [config.E2_FEATURES, config.E2_LABELS]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Not found: {path}\n"
                f"Run: python notebooks/03_preprocessing.py")

    with open(config.E2_FEATURES, "rb") as f: feat = pickle.load(f)
    with open(config.E2_LABELS,   "rb") as f: lbl  = pickle.load(f)

    X_train, X_test = feat["X_train"], feat["X_test"]
    y_train, y_test = lbl["y_train"],  lbl["y_test"]
    t_le            = lbl["label_encoder"]

    if verbose:
        print(f"\n  Train  : {X_train.shape}")
        print(f"  Test   : {X_test.shape}")
        print(f"  Classes: {list(t_le.classes_)}")

    t0 = time.time()
    try:
        import xgboost as xgb
        algo  = "XGBoost"
        if verbose: print(f"\n  Training XGBoost (300 trees, lr=0.05)...")
        model = xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42,
            n_jobs=-1, verbosity=0
        )
    except ImportError:
        algo  = "GradientBoosting"
        if verbose: print(f"\n  XGBoost not found → GradientBoostingClassifier")
        model = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=5, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    if verbose:
        print(f"\n  Accuracy ({algo}): {acc*100:.2f}%")
        print(f"  Time: {time.time()-t0:.1f}s")
        print(classification_report(
            y_test, y_pred,
            target_names=[str(c) for c in t_le.classes_],
            zero_division=0, digits=3))

        # Class-level probabilities
        proba  = model.predict_proba(X_test)
        print("  Average predicted probabilities per class:")
        for i, cls in enumerate(t_le.classes_):
            print(f"    {cls:10s}: {proba[:,i].mean()*100:.1f}%")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.E2_MODEL, "wb") as f: pickle.dump(model, f)
    with open(config.E2_META,  "wb") as f:
        pickle.dump({
            "label_encoder":  t_le,
            "cat_encoders":   lbl["cat_encoders"],
            "scaler":         feat["scaler"],
            "feature_cols":   feat["feature_cols"]
        }, f)

    if verbose:
        print(f"\n  ✅  Model → {config.E2_MODEL}")
        print(f"  ✅  Meta  → {config.E2_META}")

    return model, acc


def predict(vitals: dict, model=None, meta=None) -> dict:
    """
    Predict health risk from a dict of vital signs.
    vitals keys: Age, BMI, Heart_Rate, Resting_Heart_Rate, Blood_Oxygen,
                 Steps_Per_Day, Sleep_Hours, Stress_Level, Calories_Burned,
                 Gender, Activity_Level, Smoking, Alcohol
    """
    if model is None:
        with open(config.E2_MODEL, "rb") as f: model = pickle.load(f)
    if meta is None:
        with open(config.E2_META,  "rb") as f: meta  = pickle.load(f)

    scaler    = meta["scaler"]
    cat_enc   = meta["cat_encoders"]
    t_le      = meta["label_encoder"]
    NUM       = config.E2_NUM_COLS
    CAT       = config.E2_CAT_COLS

    act_map = {"Low":1,"Moderate":2,"High":3}
    vitals["BMI_HeartRate"]    = vitals["BMI"] * vitals["Heart_Rate"] / 100
    vitals["StepsSleep_ratio"] = vitals["Steps_Per_Day"] / (vitals["Sleep_Hours"]+1)
    vitals["StressActivity"]   = (vitals["Stress_Level"] *
                                   act_map.get(vitals.get("Activity_Level","Moderate"), 2))

    num_vals  = [[vitals.get(c,0) for c in NUM]]
    num_sc    = scaler.transform(num_vals)
    cat_vals  = []
    for col in CAT:
        enc = cat_enc[col]
        try: cat_vals.append(int(enc.transform([str(vitals.get(col,""))])[0]))
        except: cat_vals.append(0)

    import numpy as np
    X     = np.hstack([num_sc, [cat_vals]])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    level = t_le.inverse_transform([pred])[0]

    return {
        "risk_level":  level,
        "probabilities": {
            cls: round(float(proba[i])*100, 2)
            for i, cls in enumerate(t_le.classes_)
        }
    }


if __name__ == "__main__":
    model, acc = train()
    print(f"\n  Quick test:")
    r = predict({
        "Age":35,"BMI":26.0,"Heart_Rate":78,"Resting_Heart_Rate":70,
        "Blood_Oxygen":97.5,"Steps_Per_Day":5000,"Sleep_Hours":6.5,
        "Stress_Level":7,"Calories_Burned":1900,
        "Gender":"Male","Activity_Level":"Low","Smoking":"Yes","Alcohol":"No"
    })
    print(f"  Risk level: {r['risk_level']}")
    print(f"  Probabilities: {r['probabilities']}")