"""
Engine 4 — Health Text Analyzer: NLP Free Text Disease Classifier
=================================================================
Algorithm : TF-IDF + LinearSVC (fallback: MultinomialNB)
Data      : data/processed/e4_features.pkl + e4_labels.pkl
Output    : data/models/e4_svm_model.pkl + e4_meta.pkl

Run standalone: python src/models/nlp_model.py
"""
import os, sys, pickle, time, re, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


def train(verbose: bool = True) -> tuple:
    if verbose:
        print("\n" + "═"*55)
        print("  HEALTH TEXT ANALYZER — ENGINE 4 (TF‑IDF + SVM)")
        print("═"*55)

    for path in [config.E4_FEATURES, config.E4_LABELS]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Not found: {path}\n"
                f"Run: python notebooks/03_preprocessing.py")

    with open(config.E4_FEATURES, "rb") as f: feat = pickle.load(f)
    with open(config.E4_LABELS,   "rb") as f: lbl  = pickle.load(f)

    X_train, X_test = feat["X_train"], feat["X_test"]
    y_train, y_test = lbl["y_train"],  lbl["y_test"]
    le              = lbl["label_encoder"]
    tfidf           = feat["tfidf"]

    if verbose:
        print(f"\n  Train matrix : {X_train.shape}")
        print(f"  Test matrix  : {X_test.shape}")
        print(f"  Vocabulary   : {len(tfidf.vocabulary_)}")
        print(f"  Labels       : {len(le.classes_)}")

    t0 = time.time()

    # Train Naive Bayes
    if verbose: print(f"\n  Training MultinomialNB (alpha=0.1)...")
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test))

    # Train LinearSVC
    if verbose: print(f"  Training LinearSVC (C=1.0)...")
    svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    svm.fit(X_train, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test))

    if verbose:
        print(f"\n  NaiveBayes accuracy : {nb_acc*100:.2f}%")
        print(f"  LinearSVC  accuracy : {svm_acc*100:.2f}%")

    # Pick the better model
    if svm_acc >= nb_acc:
        best, best_acc, algo = svm, svm_acc, "LinearSVC"
    else:
        best, best_acc, algo  = nb,  nb_acc,  "NaiveBayes"

    if verbose:
        print(f"\n  ✅  Selected: {algo} ({best_acc*100:.2f}%)")
        print(f"  Time: {time.time()-t0:.1f}s")
        print(f"\n  Classification Report ({algo}):")
        print(classification_report(
            y_test, best.predict(X_test),
            target_names=[str(c) for c in le.classes_],
            zero_division=0, digits=3))

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.E4_MODEL, "wb") as f: pickle.dump(best, f)
    with open(config.E4_META,  "wb") as f:
        pickle.dump({"label_encoder": le, "tfidf": tfidf}, f)

    if verbose:
        print(f"  ✅  Model → {config.E4_MODEL}")
        print(f"  ✅  Meta  → {config.E4_META}")

    return best, best_acc


def _clean_text(text: str) -> str:
    try:
        import nltk
        from nltk.corpus import stopwords
        try: stop = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            stop = set(stopwords.words("english"))
    except ImportError:
        stop = {"i","me","my","we","you","he","she","it","they","this","that",
                "is","are","was","were","be","been","have","has","had","do",
                "does","did","will","would","could","should","the","a","an",
                "and","but","or","in","on","at","to","for","of","with","not"}
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in stop and len(w) > 2)


def predict(text: str, model=None, meta=None) -> dict:
    """
    Predict disease from free-text symptom description.
    """
    if model is None:
        with open(config.E4_MODEL, "rb") as f: model = pickle.load(f)
    if meta is None:
        with open(config.E4_META,  "rb") as f: meta  = pickle.load(f)

    le    = meta["label_encoder"]
    tfidf = meta["tfidf"]

    cleaned = _clean_text(text)
    X       = tfidf.transform([cleaned])
    pred    = model.predict(X)[0]
    disease = le.inverse_transform([pred])[0]

    # Get confidence scores
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)[0]
        top3i  = np.argsort(scores)[-3:][::-1]
        rng    = scores.max() - scores.min() + 1e-9
        pcts   = (scores[top3i] - scores.min()) / rng * 55 + 45
    else:
        proba  = model.predict_proba(X)[0]
        top3i  = np.argsort(proba)[-3:][::-1]
        pcts   = proba[top3i] * 100

    return {
        "top_prediction": disease,
        "confidence":     round(float(pcts[0]), 1),
        "top3": [
            {"disease": le.classes_[i], "confidence": round(float(p),1)}
            for i,p in zip(top3i, pcts)
        ]
    }


if __name__ == "__main__":
    model, acc = train()
    test_text = ("I have a severe skin rash on my arms that is red, "
                 "itchy and covered in dry scaly patches. It burns when I scratch.")
    print(f"\n  Quick test:")
    print(f"  Input: '{test_text[:60]}...'")
    r = predict(test_text)
    print(f"  Prediction : {r['top_prediction']} ({r['confidence']:.1f}%)")
    print(f"  Top 3      : {r['top3']}")