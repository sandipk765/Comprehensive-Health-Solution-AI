"""
Engine 1 — Symptom Disease Predictor
======================================
Algorithm : Random Forest Classifier
Data      : data/processed/e1_features.pkl + e1_labels.pkl
Output    : data/models/e1_rf_model.pkl + e1_meta.pkl

Run standalone: python src/models/symptom_ml_model.py
Or via        : python train_all_models.py
"""
import os, sys, pickle, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train(n_estimators: int = 200, max_depth=None, verbose: bool = True) -> tuple:
    """
    Train Random Forest on preprocessed symptom features.
    Returns (model, accuracy).
    """
    if verbose:
        print("\n" + "═"*55)
        print("  ENGINE 1 — Symptom Checker (Random Forest)")
        print("═"*55)

    # ── Load preprocessed data ──────────────────────────────
    for path in [config.E1_FEATURES, config.E1_LABELS]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Not found: {path}\n"
                f"Run: python notebooks/03_preprocessing.py")

    with open(config.E1_FEATURES, "rb") as f: feat = pickle.load(f)
    with open(config.E1_LABELS,   "rb") as f: lbl  = pickle.load(f)

    X_train = feat["X_train"]
    X_test  = feat["X_test"]
    y_train = lbl["y_train"]
    y_test  = lbl["y_test"]
    le      = lbl["label_encoder"]

    if verbose:
        print(f"\n  Train : {X_train.shape}")
        print(f"  Test  : {X_test.shape}")
        print(f"  Classes: {len(le.classes_)}")
        print(f"\n  Training {n_estimators} trees (n_jobs=-1)...")

    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",   # handles class imbalance
        random_state=42,
        n_jobs=-1                  # use all CPU cores
    )
    model.fit(X_train, y_train)

    # ── Evaluate ─────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    if verbose:
        print(f"\n  Accuracy : {acc*100:.2f}%")
        print(f"  Time     : {time.time()-t0:.1f}s")
        print(f"\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=[str(c) for c in le.classes_],
            zero_division=0, digits=3))

        # Top-5 important features (symptoms)
        syms   = feat["all_symptoms"]
        imp    = model.feature_importances_
        top5i  = np.argsort(imp)[-5:][::-1]
        print("  Top 5 most predictive symptoms:")
        for i in top5i:
            print(f"    {syms[i]:40s}: {imp[i]:.4f}")

    # ── Save ─────────────────────────────────────────────────
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.E1_MODEL, "wb") as f: pickle.dump(model, f)
    with open(config.E1_META,  "wb") as f:
        pickle.dump({
            "label_encoder": le,
            "all_symptoms":  feat["all_symptoms"],
            "severity_map":  feat["severity_map"]
        }, f)

    if verbose:
        print(f"\n  ✅  Model  → {config.E1_MODEL}")
        print(f"  ✅  Meta   → {config.E1_META}")

    return model, acc


def predict(symptoms: list, model=None, meta=None) -> dict:
    """
    Predict disease from a list of symptom strings.
    Returns top-3 predictions with confidence scores.
    """
    if model is None:
        with open(config.E1_MODEL, "rb") as f: model = pickle.load(f)
    if meta is None:
        with open(config.E1_META,  "rb") as f: meta  = pickle.load(f)

    all_syms  = meta["all_symptoms"]
    sev_map   = meta["severity_map"]
    le        = meta["label_encoder"]
    sym2idx   = {s:i for i,s in enumerate(all_syms)}

    vec = np.zeros(len(all_syms))
    for s in symptoms:
        key = str(s).strip().lower().replace(" ","_")
        if key in sym2idx:
            vec[sym2idx[key]] = sev_map.get(key, 1)

    proba  = model.predict_proba(vec.reshape(1,-1))[0]
    top3i  = np.argsort(proba)[-3:][::-1]
    return {
        "top_prediction": le.classes_[top3i[0]],
        "confidence":     round(float(proba[top3i[0]])*100, 2),
        "top3": [
            {"disease": le.classes_[i],
             "confidence": round(float(proba[i])*100, 2)}
            for i in top3i
        ]
    }


if __name__ == "__main__":
    model, acc = train()
    print(f"\n  Quick test with sample symptoms:")
    result = predict(["itching","skin_rash","nodal_skin_eruptions"])
    print(f"  Input symptoms : itching, skin_rash, nodal_skin_eruptions")
    print(f"  Prediction     : {result['top_prediction']} ({result['confidence']:.1f}%)")