"""
SYMPTOM AGENT — NLP Symptom Extraction
========================================
Extracts and normalises symptoms from:
  - Structured list (checkboxes from UI)
  - Free text ("I have fever and headache since 3 days")
  - Computes severity score using Symptom-severity.csv weights
"""

import re
import pandas as pd
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


class SymptomAgent:

    # All known symptom keywords for free-text extraction
    COMMON_SYMPTOM_KEYWORDS = [
        "itching", "skin_rash", "nodal_skin_eruptions", "continuous_sneezing",
        "shivering", "chills", "joint_pain", "stomach_pain", "acidity",
        "ulcers_on_tongue", "muscle_wasting", "vomiting", "burning_micturition",
        "spotting_urination", "fatigue", "weight_gain", "anxiety", "cold_hands_and_feets",
        "mood_swings", "weight_loss", "restlessness", "lethargy", "patches_in_throat",
        "irregular_sugar_level", "cough", "high_fever", "sunken_eyes", "breathlessness",
        "sweating", "dehydration", "indigestion", "headache", "yellowish_skin",
        "dark_urine", "nausea", "loss_of_appetite", "pain_behind_the_eyes",
        "back_pain", "constipation", "abdominal_pain", "diarrhoea", "mild_fever",
        "yellow_urine", "yellowing_of_eyes", "acute_liver_failure", "fluid_overload",
        "swelling_of_stomach", "swelled_lymph_nodes", "malaise", "blurred_and_distorted_vision",
        "phlegm", "throat_irritation", "redness_of_eyes", "sinus_pressure",
        "runny_nose", "congestion", "chest_pain", "weakness_in_limbs",
        "fast_heart_rate", "pain_during_bowel_movements", "pain_in_anal_region",
        "bloody_stool", "irritation_in_anus", "neck_pain", "dizziness",
        "cramps", "bruising", "obesity", "swollen_legs", "swollen_blood_vessels",
        "puffy_face_and_eyes", "enlarged_thyroid", "brittle_nails",
        "swollen_extremities", "excessive_hunger", "extra_marital_contacts",
        "drying_and_tingling_lips", "slurred_speech", "knee_pain", "hip_joint_pain",
        "muscle_weakness", "stiff_neck", "swelling_joints", "movement_stiffness",
        "spinning_movements", "loss_of_balance", "unsteadiness",
        "weakness_of_one_body_side", "loss_of_smell", "bladder_discomfort",
        "foul_smell_ofurine", "continuous_feel_of_urine", "passage_of_gases",
        "internal_itching", "toxic_look_typhos", "depression", "irritability",
        "muscle_pain", "altered_sensorium", "red_spots_over_body", "belly_pain",
        "abnormal_menstruation", "dischromic_patches", "watering_from_eyes",
        "increased_appetite", "polyuria", "family_history", "mucoid_sputum",
        "rusty_sputum", "lack_of_concentration", "visual_disturbances",
        "receiving_blood_transfusion", "receiving_unsterile_injections", "coma",
        "stomach_bleeding", "distention_of_abdomen", "history_of_alcohol_consumption",
        "blood_in_sputum", "prominent_veins_on_calf", "palpitations",
        "painful_walking", "pus_filled_pimples", "blackheads", "scurring",
        "skin_peeling", "silver_like_dusting", "small_dents_in_nails",
        "inflammatory_nails", "blister", "red_sore_around_nose",
        "yellow_crust_ooze", "fever", "body_ache", "rash",
    ]

    def __init__(self, severity_csv_path: str = None):
        self.severity_map = {}
        path = severity_csv_path or config.SYMPTOM_SEVERITY
        try:
            df = pd.read_csv(path)
            for _, row in df.iterrows():
                sym = str(row["Symptom"]).strip().lower().replace(" ", "_")
                self.severity_map[sym] = int(row["weight"])
        except Exception:
            pass

    def _clean(self, s: str) -> str:
        return str(s).strip().lower().replace(" ", "_")

    def process_structured(self, symptoms: list) -> dict:
        """Input: list of symptom strings from multiselect UI."""
        cleaned = [self._clean(s) for s in symptoms if s]
        severity_scores = {s: self.severity_map.get(s, 1) for s in cleaned}
        return {
            "symptoms":        cleaned,
            "severity_scores": severity_scores,
            "total_severity":  sum(severity_scores.values()),
            "symptom_count":   len(cleaned),
            "input_type":      "structured"
        }

    def process_free_text(self, text: str) -> dict:
        """Input: natural language text description."""
        text_norm = text.lower().replace(" ", "_")
        found = []
        for sym in self.COMMON_SYMPTOM_KEYWORDS:
            # Match both underscore and space versions
            if sym in text_norm or sym.replace("_", " ") in text.lower():
                found.append(sym)
        result = self.process_structured(found)
        result["input_type"] = "free_text"
        result["original_text"] = text
        return result

    def get_all_symptoms(self) -> list:
        """Return all known symptoms for UI dropdown."""
        return sorted(self.COMMON_SYMPTOM_KEYWORDS)