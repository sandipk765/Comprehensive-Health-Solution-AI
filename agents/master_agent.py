"""
MASTER AGENT — Comprehensive Health Solution AI
=================================================
Orchestrates all sub-agents and produces a unified health report.

Sub-agents:
  SymptomAgent   → NLP extraction + structured symptom list
  DiagnosisAgent → ML-based disease prediction
  ImageAgent     → CNN skin disease analysis
  ClimateAgent   → Weather-correlated disease prediction
  NutritionAgent → Personalized diet + workout plans
  EmergencyAgent → Critical condition detection + alerts
"""

import os
import sys
import pickle
import datetime
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config

# ─────────────────────────────────────────────────────────────
# EMERGENCY AGENT
# ─────────────────────────────────────────────────────────────
class EmergencyAgent:
    """
    Detects critical/emergency health conditions based on
    predicted disease names and user vital signs.
    """

    CRITICAL_DISEASES = {
        "Heart attack", "Paralysis (brain hemorrhage)", "Sepsis",
        "Hepatitis B", "Hepatitis C", "Hepatitis D", "Tuberculosis",
        "AIDS", "Dengue", "Malaria"
    }

    CRITICAL_VITALS = {
        "blood_oxygen_below_90":  "⚠️ CRITICAL: Blood oxygen below 90% — seek emergency care immediately",
        "heart_rate_above_150":   "⚠️ ALERT: Heart rate above 150 bpm — possible cardiac event",
        "heart_rate_below_40":    "⚠️ ALERT: Heart rate below 40 bpm — possible bradycardia",
        "stress_above_9":         "⚠️ HIGH STRESS: Consider immediate mental health support",
    }

    def check(self, predicted_disease: str = None, vitals: dict = None) -> dict:
        """Returns emergency status and any alerts."""
        alerts = []
        is_emergency = False

        if predicted_disease:
            if any(predicted_disease.lower() in d.lower() or d.lower() in predicted_disease.lower()
                   for d in self.CRITICAL_DISEASES):
                alerts.append(f"🚨 CRITICAL DISEASE DETECTED: {predicted_disease} — Consult a doctor immediately!")
                is_emergency = True

        if vitals:
            if vitals.get("Blood_Oxygen", 100) < 90:
                alerts.append(self.CRITICAL_VITALS["blood_oxygen_below_90"])
                is_emergency = True
            if vitals.get("Heart_Rate", 75) > 150:
                alerts.append(self.CRITICAL_VITALS["heart_rate_above_150"])
                is_emergency = True
            if vitals.get("Heart_Rate", 75) < 40:
                alerts.append(self.CRITICAL_VITALS["heart_rate_below_40"])
            if vitals.get("Stress_Level", 5) > 9:
                alerts.append(self.CRITICAL_VITALS["stress_above_9"])

        return {
            "is_emergency": is_emergency,
            "alerts": alerts,
            "emergency_contact": "📞 Emergency: 112 (India) | Hospital helpline: 104"
        }


# ─────────────────────────────────────────────────────────────
# SYMPTOM AGENT
# ─────────────────────────────────────────────────────────────
class SymptomAgent:
    """
    Processes user-provided symptoms.
    - Accepts structured (list) or unstructured (free text) input
    - Normalizes symptom names
    - Computes total severity score
    """

    def __init__(self, severity_map: dict):
        self.severity_map = severity_map

    def _normalize(self, s: str) -> str:
        return s.strip().lower().replace(" ", "_")

    def process_structured(self, symptoms: list) -> dict:
        """Input: list of symptom strings"""
        normalized = [self._normalize(s) for s in symptoms]
        severity_scores = {s: self.severity_map.get(s, 1) for s in normalized}
        total_severity = sum(severity_scores.values())

        return {
            "symptoms": normalized,
            "severity_scores": severity_scores,
            "total_severity": total_severity,
            "symptom_count": len(normalized)
        }

    def process_free_text(self, text: str) -> dict:
        """Input: free text like 'I have fever and headache'"""
        # Basic keyword extraction
        common_symptoms = [
            "fever", "headache", "cough", "fatigue", "nausea", "vomiting",
            "rash", "itching", "pain", "dizziness", "breathlessness",
            "chills", "sweating", "loss_of_appetite", "weight_loss",
            "joint_pain", "muscle_pain", "sore_throat", "runny_nose"
        ]
        text_lower = text.lower().replace(" ", "_")
        found = [s for s in common_symptoms if s.replace("_", "") in text_lower.replace("_", "")]
        return self.process_structured(found) if found else {
            "symptoms": [], "severity_scores": {}, "total_severity": 0, "symptom_count": 0
        }


# ─────────────────────────────────────────────────────────────
# DIAGNOSIS AGENT
# ─────────────────────────────────────────────────────────────
class DiagnosisAgent:
    """
    Runs the ML models to predict disease.
    Supports Engine 1 (Symptom RF) and Engine 2 (Health Risk XGB).
    """

    def __init__(self):
        self.e1_model = None
        self.e1_le = None
        self.e1_symptoms = None
        self.e1_severity_map = None
        self._load_models()

    def _load_models(self):
        try:
            with open(config.E1_MODEL_PKL, "rb") as f:
                self.e1_model = pickle.load(f)
            with open(config.E1_ENCODER_PKL, "rb") as f:
                meta = pickle.load(f)
            self.e1_le = meta["label_encoder"]
            self.e1_symptoms = meta["all_symptoms"]
            self.e1_severity_map = meta["severity_map"]
        except FileNotFoundError:
            pass  # Models not trained yet

    def predict_from_symptoms(self, symptom_data: dict) -> dict:
        """Takes output from SymptomAgent and returns disease prediction."""
        if self.e1_model is None:
            return {"error": "Engine 1 model not trained. Run train_all_models.py first."}

        from src.preprocessing.engine1_preprocessor import encode_user_symptoms
        symptoms = symptom_data.get("symptoms", [])

        if not symptoms:
            return {"error": "No symptoms provided"}

        X = encode_user_symptoms(symptoms, self.e1_symptoms, self.e1_severity_map)
        proba = self.e1_model.predict_proba(X)[0]
        top3_idx = np.argsort(proba)[-3:][::-1]

        predictions = []
        for idx in top3_idx:
            predictions.append({
                "disease": self.e1_le.classes_[idx],
                "confidence": round(float(proba[idx]) * 100, 2)
            })

        return {
            "top_prediction": predictions[0]["disease"],
            "confidence": predictions[0]["confidence"],
            "top3": predictions
        }


# ─────────────────────────────────────────────────────────────
# IMAGE AGENT
# ─────────────────────────────────────────────────────────────
class ImageAgent:
    """
    Runs the CNN model to classify skin disease from an uploaded image.
    """

    CNN_MODEL_PATH = os.path.join(
        os.path.dirname(__file__), "..", "data", "models", "cnn_skin_model.keras"
    )
    CLASS_NAMES = ["acne", "eczema", "fever_blister", "psoriasis", "rash"]

    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self):
        import tensorflow as tf
        if os.path.exists(self.CNN_MODEL_PATH):
            try:
                self.model = tf.keras.models.load_model(self.CNN_MODEL_PATH)
            except Exception:
                self.model = None

    def predict(self, image_array: np.ndarray) -> dict:
        """
        Predict skin disease from preprocessed image array (1, 224, 224, 3).
        Returns sorted {class_name: probability} dict.
        """
        if self.model is None:
            return {"error": "CNN model not trained. Run src/models/cnn_model.py first."}

        proba = self.model.predict(image_array, verbose=0)[0]
        results = {
            self.CLASS_NAMES[i]: round(float(proba[i]) * 100, 2)
            for i in range(len(self.CLASS_NAMES))
        }
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

        top = list(sorted_results.items())[0]
        return {
            "predicted_condition": top[0],
            "confidence": top[1],
            "all_probabilities": sorted_results
        }


# ─────────────────────────────────────────────────────────────
# CLIMATE AGENT
# ─────────────────────────────────────────────────────────────
class ClimateAgent:
    """
    Predicts weather-correlated disease using Engine 3 (LightGBM).
    Optionally fetches live weather data from OpenWeatherMap API.
    """

    def __init__(self):
        self.model = None
        self.scaler = None
        self.le = None
        self.cont_cols = None
        self.bin_cols = None
        self._load_model()

    def _load_model(self):
        try:
            with open(config.E3_MODEL_PKL, "rb") as f:
                self.model = pickle.load(f)
            with open(config.E3_SCALER_PKL, "rb") as f:
                self.scaler = pickle.load(f)
            with open(config.E3_ENCODER_PKL, "rb") as f:
                meta = pickle.load(f)
            self.le = meta["label_encoder"]
            self.cont_cols = meta["continuous_cols"]
            self.bin_cols = meta["binary_cols"]
        except FileNotFoundError:
            pass

    def predict(self, user_data: dict) -> dict:
        from src.preprocessing.engine3_preprocessor import encode_user_input
        if self.model is None:
            return {"error": "Engine 3 model not trained."}

        X = encode_user_input(user_data, self.scaler, self.cont_cols, self.bin_cols)
        pred = self.model.predict(X)[0]
        disease = self.le.inverse_transform([pred])[0]
        return {"predicted_disease": disease, "context": "weather+symptoms"}

    def get_live_weather(self, city: str, api_key: str = None) -> dict:
        """Fetch real weather data from OpenWeatherMap API."""
        if not api_key:
            return {"error": "No API key. Add OPENWEATHER_API_KEY to .env file"}

        import requests
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        try:
            r = requests.get(url, timeout=5)
            data = r.json()
            return {
                "Temperature (C)": data["main"]["temp"],
                "Humidity": data["main"]["humidity"] / 100,
                "Wind Speed (km/h)": data["wind"]["speed"] * 3.6,
                "city": city
            }
        except Exception as e:
            return {"error": str(e)}


# ─────────────────────────────────────────────────────────────
# NUTRITION AGENT
# ─────────────────────────────────────────────────────────────
class NutritionAgent:
    """
    Provides personalized diet + workout recommendations.
    Uses: diets.csv, workout.csv, Personalized_Diet_Recommendations.csv
    """

    def __init__(self, recommender=None):
        self.recommender = recommender

    def get_plan(self, disease: str, bmi: float = None, age: int = None) -> dict:
        """Get full nutrition + workout plan for a disease."""
        if self.recommender is None:
            return {
                "diet": ["Balanced diet", "Stay hydrated"],
                "workout": ["Light walking 30 mins/day"],
                "personalized": False
            }

        rec = self.recommender.get_recommendations(disease)
        plan = {
            "diet": rec.get("diet", []),
            "workout": rec.get("workout", []),
            "personalized": True
        }

        # Add BMI-specific advice
        if bmi:
            if bmi > 30:
                plan["diet"].append("🥗 Reduce caloric intake — focus on vegetables, lean protein")
                plan["workout"].append("🏃 30-45 mins cardio daily for weight management")
            elif bmi < 18.5:
                plan["diet"].append("🍚 Increase caloric intake with nutrient-dense foods")
                plan["workout"].append("🏋️ Resistance training to build muscle mass")

        return plan


# ─────────────────────────────────────────────────────────────
# MASTER AGENT
# ─────────────────────────────────────────────────────────────
class MasterAgent:
    """
    Orchestrates all sub-agents and produces a unified health report.
    This is the single entry point for the entire AI system.
    """

    def __init__(self, recommender=None):
        print("  [MASTER] Initializing all agents...")

        # Load severity map for SymptomAgent
        severity_map = {}
        try:
            with open(config.E1_ENCODER_PKL, "rb") as f:
                meta = pickle.load(f)
            severity_map = meta.get("severity_map", {})
        except FileNotFoundError:
            pass

        self.symptom_agent   = SymptomAgent(severity_map)
        self.diagnosis_agent = DiagnosisAgent()
        self.image_agent     = ImageAgent()
        self.climate_agent   = ClimateAgent()
        self.nutrition_agent = NutritionAgent(recommender)
        self.emergency_agent = EmergencyAgent()

        print("  [MASTER] ✅ All agents ready")

    def run(self,
            symptoms: list = None,
            free_text: str = None,
            image_array: np.ndarray = None,
            weather_data: dict = None,
            vitals: dict = None) -> dict:
        """
        Master orchestration method.
        Accepts any combination of inputs and returns a full health report.
        """
        report = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symptom_analysis": None,
            "disease_prediction": None,
            "image_analysis": None,
            "climate_prediction": None,
            "nutrition_plan": None,
            "emergency": None,
            "final_diagnosis": None,
            "confidence": 0.0
        }

        # ─── Step 1: Symptom Agent ───
        if symptoms:
            report["symptom_analysis"] = self.symptom_agent.process_structured(symptoms)
        elif free_text:
            report["symptom_analysis"] = self.symptom_agent.process_free_text(free_text)

        # ─── Step 2: Diagnosis Agent ───
        if report["symptom_analysis"] and report["symptom_analysis"].get("symptoms"):
            report["disease_prediction"] = self.diagnosis_agent.predict_from_symptoms(
                report["symptom_analysis"]
            )

        # ─── Step 3: Image Agent ───
        if image_array is not None:
            report["image_analysis"] = self.image_agent.predict(image_array)

        # ─── Step 4: Climate Agent ───
        if weather_data:
            report["climate_prediction"] = self.climate_agent.predict(weather_data)

        # ─── Step 5: Emergency Agent ───
        top_disease = None
        if report["disease_prediction"] and "top_prediction" in report["disease_prediction"]:
            top_disease = report["disease_prediction"]["top_prediction"]
        elif report["image_analysis"] and "predicted_condition" in report["image_analysis"]:
            top_disease = report["image_analysis"]["predicted_condition"]

        report["emergency"] = self.emergency_agent.check(
            predicted_disease=top_disease,
            vitals=vitals
        )

        # ─── Step 6: Nutrition Agent ───
        if top_disease:
            bmi = vitals.get("BMI") if vitals else None
            age = vitals.get("Age") if vitals else None
            report["nutrition_plan"] = self.nutrition_agent.get_plan(top_disease, bmi, age)

        # ─── Step 7: Consolidate final diagnosis ───
        report["final_diagnosis"] = top_disease or "Insufficient data for diagnosis"
        if report["disease_prediction"]:
            report["confidence"] = report["disease_prediction"].get("confidence", 0.0)

        return report