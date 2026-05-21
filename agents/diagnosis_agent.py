"""
DIAGNOSIS AGENT — ML Disease Prediction
==========================================
Runs Engine 1 (Random Forest) to predict disease from symptoms.
Also runs Engine 2 (XGBoost) to predict Health Risk level.
"""

import os
import sys
import pickle
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


class DiagnosisAgent:

    def __init__(self):
        # Engine 1: Symptom → Disease
        self.e1_model, self.e1_le = None, None
        self.e1_symptoms, self.e1_severity_map = None, {}
        # Engine 2: Vitals → Risk
        self.e2_model, self.e2_scaler = None, None
        self.e2_cat_encoders, self.e2_target_le = None, None
        self._load()

    def _load(self):
        try:
            with open(config.E1_MODEL_PKL, "rb") as f:
                self.e1_model = pickle.load(f)
            with open(config.E1_ENCODER_PKL, "rb") as f:
                m = pickle.load(f)
            self.e1_le           = m["label_encoder"]
            self.e1_symptoms     = m["all_symptoms"]
            self.e1_severity_map = m["severity_map"]
        except FileNotFoundError:
            pass

        try:
            with open(config.E2_MODEL_PKL, "rb") as f:
                self.e2_model = pickle.load(f)
            with open(config.E2_SCALER_PKL, "rb") as f:
                self.e2_scaler = pickle.load(f)
            with open(config.E2_ENCODER_PKL, "rb") as f:
                m = pickle.load(f)
            self.e2_cat_encoders = m["cat_encoders"]
            self.e2_target_le    = m["target_le"]
        except FileNotFoundError:
            pass

    @property
    def is_e1_ready(self):
        return self.e1_model is not None

    @property
    def is_e2_ready(self):
        return self.e2_model is not None

    def predict_disease(self, symptom_data: dict) -> dict:
        """
        Predict disease from SymptomAgent output dict.
        Returns top-3 predictions with confidence scores.
        """
        if not self.is_e1_ready:
            return {"error": "Engine 1 not trained. Run train_all_models.py"}

        from src.preprocessing.engine1_preprocessor import encode_user_symptoms
        symptoms = symptom_data.get("symptoms", [])
        if not symptoms:
            return {"error": "No symptoms provided"}

        X     = encode_user_symptoms(symptoms, self.e1_symptoms, self.e1_severity_map)
        proba = self.e1_model.predict_proba(X)[0]
        top3  = np.argsort(proba)[-3:][::-1]

        predictions = [
            {"disease": self.e1_le.classes_[i],
             "confidence": round(float(proba[i]) * 100, 2)}
            for i in top3
        ]
        return {
            "top_prediction": predictions[0]["disease"],
            "confidence":     predictions[0]["confidence"],
            "top3":           predictions,
            "engine":         "Random Forest"
        }

    def predict_health_risk(self, vitals: dict) -> dict:
        """
        Predict health risk level (Low / Medium / High) from vitals.
        """
        if not self.is_e2_ready:
            return {"error": "Engine 2 not trained. Run train_all_models.py"}

        from src.preprocessing.engine2_preprocessor import encode_user_input
        X     = encode_user_input(vitals, self.e2_scaler, self.e2_cat_encoders)
        pred  = self.e2_model.predict(X)[0]
        proba = self.e2_model.predict_proba(X)[0]
        label = self.e2_target_le.inverse_transform([pred])[0]

        return {
            "risk_level":   label,
            "probabilities": {
                cls: round(float(proba[i]) * 100, 2)
                for i, cls in enumerate(self.e2_target_le.classes_)
            },
            "engine": "XGBoost"
        }