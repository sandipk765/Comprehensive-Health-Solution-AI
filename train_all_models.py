"""
STEP 4 — Train All Models
===========================
Loads preprocessed .pkl files → trains 4 ML models → saves trained models.

Engine 1  Random Forest     (Symptom → Disease)
Engine 2  XGBoost           (Vitals  → Health Risk)
Engine 3  LightGBM          (Weather → Disease)
Engine 4  TF-IDF + SVM      (Text    → Disease)

Command: python train_all_models.py
Needs:   data/processed/*.pkl  (run 03_preprocessing.py first)
Output:  data/models/*.pkl
"""
import os, sys, pickle, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

os.makedirs(config.MODELS_DIR, exist_ok=True)

def hdr(title):
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print(f"{'═'*65}")

def load_pkl(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n  ❌  NOT FOUND: {path}"
            f"\n  ▶  Run:  python notebooks/03_preprocessing.py  first.\n")
    with open(path,"rb") as f:
        data = pickle.load(f)
    print(f"  📂  Loaded {label}")
    return data

def dump(obj, path, label):
    with open(path,"wb") as f: pickle.dump(obj,f)
    kb = os.path.getsize(path)/1024
    print(f"  💾  {label} saved → {os.path.basename(path)} ({kb:.1f} KB)")

def report(name, y_test, y_pred, classes=None):
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  ✅  {name} Accuracy: {acc*100:.2f}%")
    if classes is not None:
        print(classification_report(
            y_test, y_pred,
            target_names=[str(c) for c in classes],
            zero_division=0,
            digits=3
        ))
    return acc


# ─────────────────────────────────────────────────────────────
# ENGINE 1 — Random Forest  (Symptom → Disease)
# ─────────────────────────────────────────────────────────────
def train_e1():
    hdr("ENGINE 1 — Symptom Checker  (Random Forest)")
    t0 = time.time()

    feat = load_pkl(config.E1_FEATURES, "E1 features")
    lbl  = load_pkl(config.E1_LABELS,   "E1 labels")
    X_tr, X_te = feat["X_train"], feat["X_test"]
    y_tr, y_te = lbl["y_train"],  lbl["y_test"]
    le         = lbl["label_encoder"]

    print(f"\n  Train: {X_tr.shape} | Test: {X_te.shape} | Classes: {len(le.classes_)}")
    print(f"  Training Random Forest (200 trees, max_depth=None)...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = report("Engine 1 (Symptom → Disease)", y_te, y_pred, le.classes_)

    dump(model, config.E1_MODEL, "E1 RandomForest model")
    dump({"label_encoder":le,
          "all_symptoms":feat["all_symptoms"],
          "severity_map":feat["severity_map"]},
         config.E1_META, "E1 metadata")
    print(f"  ⏱️  Done in {time.time()-t0:.1f}s")
    return model, acc


# ─────────────────────────────────────────────────────────────
# ENGINE 2 — XGBoost  (Vitals → Health Risk)
# ─────────────────────────────────────────────────────────────
def train_e2():
    hdr("ENGINE 2 — Health Risk Predictor  (XGBoost)")
    t0 = time.time()

    feat = load_pkl(config.E2_FEATURES, "E2 features")
    lbl  = load_pkl(config.E2_LABELS,   "E2 labels")
    X_tr, X_te = feat["X_train"], feat["X_test"]
    y_tr, y_te = lbl["y_train"],  lbl["y_test"]
    t_le       = lbl["label_encoder"]

    print(f"\n  Train: {X_tr.shape} | Classes: {list(t_le.classes_)}")

    try:
        import xgboost as xgb
        print(f"  Training XGBoost (300 trees, lr=0.05)...")
        model = xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42,
            n_jobs=-1, verbosity=0
        )
        algo = "XGBoost"
    except ImportError:
        print(f"  XGBoost not found → using GradientBoostingClassifier")
        model = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
        algo = "GradientBoosting"

    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = report(f"Engine 2 Health Risk ({algo})", y_te, y_pred, t_le.classes_)

    dump(model, config.E2_MODEL, f"E2 {algo} model")
    dump({"label_encoder":t_le,
          "cat_encoders":lbl["cat_encoders"],
          "scaler":feat["scaler"],
          "feature_cols":feat["feature_cols"]},
         config.E2_META, "E2 metadata")
    print(f"  ⏱️  Done in {time.time()-t0:.1f}s")
    return model, acc


# ─────────────────────────────────────────────────────────────
# ENGINE 3 — LightGBM  (Weather → Disease)
# ─────────────────────────────────────────────────────────────
def train_e3():
    hdr("ENGINE 3 — Weather Disease Predictor  (LightGBM)")
    t0 = time.time()

    feat = load_pkl(config.E3_FEATURES, "E3 features")
    lbl  = load_pkl(config.E3_LABELS,   "E3 labels")
    X_tr, X_te = feat["X_train"], feat["X_test"]
    y_tr, y_te = lbl["y_train"],  lbl["y_test"]
    le         = lbl["label_encoder"]

    print(f"\n  Train: {X_tr.shape} | Classes: {len(le.classes_)}")

    try:
        import lightgbm as lgb
        print(f"  Training LightGBM (300 trees, lr=0.05)...")
        model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=8,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        )
        algo = "LightGBM"
    except ImportError:
        print(f"  LightGBM not found → using RandomForest")
        model = RandomForestClassifier(
            n_estimators=200, max_depth=15, class_weight="balanced",
            random_state=42, n_jobs=-1)
        algo = "RandomForest"

    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = report(f"Engine 3 Weather Disease ({algo})", y_te, y_pred, le.classes_)

    dump(model, config.E3_MODEL, f"E3 {algo} model")
    dump({"label_encoder":le,
          "scaler":feat["scaler"],
          "continuous_cols":feat["continuous_cols"],
          "binary_cols":feat["binary_cols"]},
         config.E3_META, "E3 metadata")
    print(f"  ⏱️  Done in {time.time()-t0:.1f}s")
    return model, acc


# ─────────────────────────────────────────────────────────────
# ENGINE 4 — TF-IDF + SVM  (Text → Disease)
# ─────────────────────────────────────────────────────────────
def train_e4():
    hdr("ENGINE 4 — NLP Text Classifier  (TF-IDF + SVM)")
    t0 = time.time()

    feat = load_pkl(config.E4_FEATURES, "E4 features")
    lbl  = load_pkl(config.E4_LABELS,   "E4 labels")
    X_tr, X_te = feat["X_train"], feat["X_test"]
    y_tr, y_te = lbl["y_train"],  lbl["y_test"]
    le         = lbl["label_encoder"]

    print(f"\n  Train: {X_tr.shape} | Labels: {len(le.classes_)}")

    # Train both NB and SVM, pick the better one
    print(f"  Training Multinomial NaiveBayes...")
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_tr, y_tr)
    nb_acc = accuracy_score(y_te, nb.predict(X_te))

    print(f"  Training LinearSVC...")
    svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    svm.fit(X_tr, y_tr)
    svm_acc = accuracy_score(y_te, svm.predict(X_te))

    print(f"\n  NaiveBayes : {nb_acc*100:.2f}%")
    print(f"  LinearSVC  : {svm_acc*100:.2f}%")

    if svm_acc >= nb_acc:
        best, best_acc, algo = svm, svm_acc, "LinearSVC"
    else:
        best, best_acc, algo = nb,  nb_acc,  "NaiveBayes"

    print(f"  → Selected: {algo}")
    y_pred = best.predict(X_te)
    report(f"Engine 4 NLP Text ({algo})", y_te, y_pred, le.classes_)

    dump(best, config.E4_MODEL, f"E4 {algo} model")
    dump({"label_encoder":le,"tfidf":feat["tfidf"]},
         config.E4_META, "E4 metadata")
    print(f"  ⏱️  Done in {time.time()-t0:.1f}s")
    return best, best_acc


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*65)
    print("  COMPREHENSIVE HEALTH AI — MODEL TRAINING")
    print("  4 Engines | 4 Algorithms | 1 Command")
    print("█"*65)

    total_start = time.time()
    results = {}

    for fn, name in [(train_e1,"E1"),(train_e2,"E2"),
                      (train_e3,"E3"),(train_e4,"E4")]:
        try:
            _, acc = fn()
            results[name] = acc
        except FileNotFoundError as e:
            print(str(e))
            results[name] = None
        except Exception as e:
            print(f"  ❌  {name} failed: {e}")
            results[name] = None

    # Summary
    print("\n" + "█"*65)
    print("  TRAINING SUMMARY")
    print("█"*65)
    for engine, acc in results.items():
        status = f"{acc*100:.2f}%" if acc else "FAILED"
        print(f"  {engine}: {status}")

    total = time.time() - total_start
    all_ok = all(v is not None for v in results.values())
    print(f"\n  Total time: {total:.1f}s")
    print(f"  Models saved to: data/models/")
    if all_ok:
        print(f"\n  ✅  ALL MODELS TRAINED SUCCESSFULLY")
        print(f"  ▶   Next: streamlit run dashboard/app.py")
    print("█"*65)