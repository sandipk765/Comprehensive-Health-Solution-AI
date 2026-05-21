"""
CLIMATE AGENT — Weather-Based Disease Predictor
=================================================
Uses Engine 3 (LightGBM) to predict diseases correlated with
current weather conditions + patient symptoms.
Optionally fetches live weather from OpenWeatherMap API.
"""

import os
import sys
import pickle
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


class ClimateAgent:

    def __init__(self):
        self.model      = None
        self.scaler     = None
        self.le         = None
        self.cont_cols  = None
        self.bin_cols   = None
        self._load()

    def _load(self):
        try:
            with open(config.E3_MODEL_PKL, "rb") as f:
                self.model = pickle.load(f)
            with open(config.E3_SCALER_PKL, "rb") as f:
                self.scaler = pickle.load(f)
            with open(config.E3_ENCODER_PKL, "rb") as f:
                m = pickle.load(f)
            self.le        = m["label_encoder"]
            self.cont_cols = m["continuous_cols"]
            self.bin_cols  = m["binary_cols"]
        except FileNotFoundError:
            pass

    @property
    def is_ready(self):
        return self.model is not None

    def predict(self, user_data: dict) -> dict:
        """
        Predict disease from weather + symptom data.

        user_data keys:
          Age, Temperature (C), Humidity (0-1), Wind Speed (km/h),
          Gender (0/1), + any binary symptom columns (0/1)
        """
        if not self.is_ready:
            return {"error": "Engine 3 not trained. Run train_all_models.py"}

        from src.preprocessing.engine3_preprocessor import encode_user_input
        X    = encode_user_input(user_data, self.scaler, self.cont_cols, self.bin_cols)
        pred = self.model.predict(X)[0]
        disease = self.le.inverse_transform([pred])[0]

        proba = None
        if hasattr(self.model, "predict_proba"):
            proba_arr = self.model.predict_proba(X)[0]
            top3_idx  = np.argsort(proba_arr)[-3:][::-1]
            proba     = [
                {"disease": self.le.classes_[i], "confidence": round(float(proba_arr[i]) * 100, 2)}
                for i in top3_idx
            ]

        return {
            "predicted_disease": disease,
            "top3":              proba or [{"disease": disease, "confidence": 100.0}],
            "weather_context": {
                "temperature": user_data.get("Temperature (C)", "—"),
                "humidity":    user_data.get("Humidity", "—"),
                "wind_speed":  user_data.get("Wind Speed (km/h)", "—"),
            },
            "engine": "LightGBM"
        }

    def get_live_weather(self, city: str, api_key: str = None) -> dict:
        """Fetch real-time weather from OpenWeatherMap API."""
        if not api_key:
            # Try from environment variable
            api_key = os.environ.get("OPENWEATHER_API_KEY")
        if not api_key:
            return {"error": "No API key. Set OPENWEATHER_API_KEY in your .env file."}

        import requests
        url = (
            f"http://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={api_key}&units=metric"
        )
        try:
            r    = requests.get(url, timeout=6)
            data = r.json()
            if data.get("cod") != 200:
                return {"error": data.get("message", "City not found")}
            return {
                "Temperature (C)":   data["main"]["temp"],
                "Humidity":          data["main"]["humidity"] / 100.0,
                "Wind Speed (km/h)": round(data["wind"]["speed"] * 3.6, 1),
                "city":              data["name"],
                "country":           data["sys"]["country"],
                "description":       data["weather"][0]["description"].title()
            }
        except Exception as e:
            return {"error": str(e)}

    def get_symptom_columns(self) -> list:
        """Return list of binary symptom column names for UI checkboxes."""
        return self.bin_cols or []