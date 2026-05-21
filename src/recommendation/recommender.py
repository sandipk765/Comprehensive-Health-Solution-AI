"""
UNIFIED RECOMMENDATION ENGINE — v2.0
======================================
Handles ALL recommendation lookups for any predicted disease:
  ✅ Disease Description
  ✅ Allopathic Medicines (existing medications.csv + Kaggle CSV when added)
  ✅ Ayurvedic Medicines   (built-in DB always + Kaggle CSV when added)
  ✅ Diet Plans
  ✅ Precautions
  ✅ Workouts

Priority order for medicine data:
  1. Kaggle allopathic_medicines.csv  (if downloaded & placed in data/raw/)
  2. Existing medications.csv         (100 diseases)
  3. Built-in ALLOPATHIC_DB           (always works, covers all 41 ML diseases)

Priority order for Ayurvedic data:
  1. Kaggle ayurvedic_medicines.csv   (if downloaded & placed in data/raw/)
  2. Built-in AYURVEDIC_DB            (always works, covers all 41 ML diseases)
"""

import os
import sys
import ast
import re
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
import config
from src.recommendation.medicine_db import ALLOPATHIC_DB, AYURVEDIC_DB


# ─────────────────────────────────────
# HELPERS
# ─────────────────────────────────────

def _load_csv_safe(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()
    except Exception as e:
        print(f"  [REC] Warning reading {path}: {e}")
        return pd.DataFrame()


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower().strip())


def _parse_list_str(val) -> list:
    if pd.isna(val) or str(val).strip() == "":
        return []
    val = str(val).strip()
    if val.startswith("["):
        try:
            return ast.literal_eval(val)
        except Exception:
            inner = val.strip("[]")
            return [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
    return [val]


def _find_best_match(disease: str, data_map: dict):
    norm = _normalize(disease)
    if norm in data_map:
        return norm
    for key in data_map:
        if norm in key or key in norm:
            return key
    norm_words = set(re.findall(r"[a-z]{3,}", norm))
    best_key, best_score = None, 0
    for key in data_map:
        score = len(norm_words & set(re.findall(r"[a-z]{3,}", key)))
        if score > best_score:
            best_score, best_key = score, key
    return best_key if best_score >= 1 else None


# ─────────────────────────────────────
# MAIN RECOMMENDATION ENGINE
# ─────────────────────────────────────

class RecommendationEngine:

    def __init__(self):
        self._load_all_data()
        self._build_maps()
        print("  [REC] ✅ Recommendation engine v2.0 initialized")
        print(f"  [REC] Allopathic Kaggle CSV : {'✅ Loaded' if not self.allopathic_df.empty else '⚠️  Not found — using built-in DB (covers 41 diseases)'}")
        print(f"  [REC] Ayurvedic Kaggle CSV  : {'✅ Loaded' if not self.ayurvedic_df.empty else '⚠️  Not found — using built-in DB (covers 41 diseases)'}")

    def _load_all_data(self):
        self.symptom_desc_df       = _load_csv_safe(config.SYMPTOM_DESC)
        self.symptom_precaution_df = _load_csv_safe(config.SYMPTOM_PRECAUTION)
        self.description_df        = _load_csv_safe(config.DESCRIPTION_CSV)
        self.medications_df        = _load_csv_safe(config.MEDICATIONS_CSV)
        self.diets_df              = _load_csv_safe(config.DIETS_CSV)
        self.precautions_df        = _load_csv_safe(config.PRECAUTIONS_CSV)
        self.workout_df            = _load_csv_safe(config.WORKOUT_CSV)

        # New Kaggle paths — gracefully fallback if not present
        allopathic_path = getattr(config, "ALLOPATHIC_CSV",
            os.path.join(config.DATA_RAW_DIR, "allopathic_medicines.csv"))
        ayurvedic_path  = getattr(config, "AYURVEDIC_CSV",
            os.path.join(config.DATA_RAW_DIR, "ayurvedic_medicines.csv"))

        self.allopathic_df = _load_csv_safe(allopathic_path)
        self.ayurvedic_df  = _load_csv_safe(ayurvedic_path)

    def _find_disease_col(self, df: pd.DataFrame):
        for col in df.columns:
            if any(k in col.lower() for k in ["disease", "condition", "diagnosis"]):
                return col
        return df.columns[0] if len(df.columns) > 0 else None

    def _extract_col(self, row, keywords: list):
        for col in row.index:
            for kw in keywords:
                if kw in col.lower():
                    val = row[col]
                    if pd.notna(val) and str(val).strip():
                        return str(val)
        return None

    def _build_maps(self):
        # ── Description ──
        self.desc_map = {}
        for df in [self.symptom_desc_df, self.description_df]:
            for _, row in df.iterrows():
                key = _normalize(row.get("Disease", ""))
                val = str(row.get("Description", ""))
                if key and val:
                    self.desc_map[key] = val

        # ── Allopathic map ──
        # Layer 1: Built-in DB (baseline)
        self.allopathic_map = {}
        for disease, data in ALLOPATHIC_DB.items():
            key = _normalize(disease)
            self.allopathic_map[key] = {
                "medicines":    data.get("medicines", []),
                "dosage":       data.get("dosage", "Consult a doctor"),
                "side_effects": data.get("side_effects", []),
                "doctor_type":  data.get("doctor_type", "General Physician"),
                "source":       "Built-in DB"
            }

        # Layer 2: Merge from medications.csv
        for _, row in self.medications_df.iterrows():
            key = _normalize(row.get("Disease", ""))
            if not key:
                continue
            meds = _parse_list_str(row.get("Medication", "[]"))
            if key in self.allopathic_map:
                # Add unique extra medicines
                existing = self.allopathic_map[key]["medicines"]
                for m in meds:
                    if m not in existing:
                        existing.append(m)
            else:
                self.allopathic_map[key] = {
                    "medicines": meds, "dosage": "As prescribed",
                    "side_effects": [], "doctor_type": "General Physician",
                    "source": "medications.csv"
                }

        # Layer 3: Kaggle CSV (highest priority — overrides if present)
        if not self.allopathic_df.empty:
            dcol = self._find_disease_col(self.allopathic_df)
            if dcol:
                for _, row in self.allopathic_df.iterrows():
                    key = _normalize(str(row.get(dcol, "")))
                    if not key:
                        continue
                    meds  = self._extract_col(row, ["medicine","drug","medication","treatment"])
                    dose  = self._extract_col(row, ["dosage","dose","administration"])
                    se    = self._extract_col(row, ["side_effect","adverse","warning"])
                    doc   = self._extract_col(row, ["doctor","specialist","physician"])
                    self.allopathic_map[key] = {
                        "medicines":    _parse_list_str(meds) if meds else self.allopathic_map.get(key, {}).get("medicines", []),
                        "dosage":       dose or "As prescribed by doctor",
                        "side_effects": _parse_list_str(se) if se else [],
                        "doctor_type":  doc or "General Physician",
                        "source":       "Kaggle Dataset"
                    }

        # ── Ayurvedic map ──
        # Layer 1: Built-in DB
        self.ayurvedic_map = {}
        for disease, data in AYURVEDIC_DB.items():
            key = _normalize(disease)
            self.ayurvedic_map[key] = {
                "herbs":    data.get("herbs", []),
                "remedies": data.get("remedies", []),
                "yoga":     data.get("yoga", []),
                "notes":    data.get("notes", ""),
                "source":   "Built-in DB"
            }

        # Layer 2: Kaggle CSV (overrides if present)
        if not self.ayurvedic_df.empty:
            dcol = self._find_disease_col(self.ayurvedic_df)
            if dcol:
                for _, row in self.ayurvedic_df.iterrows():
                    key = _normalize(str(row.get(dcol, "")))
                    if not key:
                        continue
                    herbs    = self._extract_col(row, ["herb","plant","ayurvedic","ingredient"])
                    remedies = self._extract_col(row, ["remedy","treatment","preparation","formulation"])
                    yoga     = self._extract_col(row, ["yoga","exercise","asana","pranayama"])
                    notes    = self._extract_col(row, ["note","description","detail","instruction"])
                    self.ayurvedic_map[key] = {
                        "herbs":    _parse_list_str(herbs) if herbs else self.ayurvedic_map.get(key, {}).get("herbs", []),
                        "remedies": _parse_list_str(remedies) if remedies else self.ayurvedic_map.get(key, {}).get("remedies", []),
                        "yoga":     _parse_list_str(yoga) if yoga else self.ayurvedic_map.get(key, {}).get("yoga", []),
                        "notes":    str(notes) if notes else self.ayurvedic_map.get(key, {}).get("notes", ""),
                        "source":   "Kaggle Dataset"
                    }

        # ── Diet map ──
        self.diet_map = {}
        for _, row in self.diets_df.iterrows():
            key = _normalize(row.get("Disease", ""))
            if key:
                self.diet_map[key] = _parse_list_str(row.get("Diet", "[]"))

        # ── Precaution map ──
        self.precaution_map = {}
        for df in [self.symptom_precaution_df, self.precautions_df]:
            for _, row in df.iterrows():
                key = _normalize(row.get("Disease", ""))
                if key:
                    precs = [str(row.get(f"Precaution_{i}", ""))
                             for i in range(1, 5)
                             if pd.notna(row.get(f"Precaution_{i}"))]
                    self.precaution_map[key] = precs

        # ── Workout map ──
        self.workout_map = {}
        for _, row in self.workout_df.iterrows():
            key = _normalize(row.get("Disease", ""))
            if key:
                self.workout_map[key] = _parse_list_str(row.get("Workouts", "[]"))

    # ─────────────────────────────────────
    # PUBLIC METHODS
    # ─────────────────────────────────────

    def get_recommendations(self, disease: str) -> dict:
        """Get complete recommendations for any predicted disease."""
        result = {
            "disease":     disease,
            "found":       False,
            "description": "",
            "allopathic": {
                "medicines": [], "dosage": "Consult a doctor",
                "side_effects": [], "doctor_type": "General Physician",
                "source": "—"
            },
            "ayurvedic": {
                "herbs": [], "remedies": [], "yoga": [],
                "notes": "", "source": "—"
            },
            "diet":        [],
            "precautions": [],
            "workout":     []
        }

        key = _find_best_match(disease, self.desc_map)
        if key:
            result["description"] = self.desc_map[key]
            result["found"] = True

        key = _find_best_match(disease, self.allopathic_map)
        if key:
            result["allopathic"] = self.allopathic_map[key]
            result["found"] = True

        key = _find_best_match(disease, self.ayurvedic_map)
        if key:
            result["ayurvedic"] = self.ayurvedic_map[key]
            result["found"] = True

        key = _find_best_match(disease, self.diet_map)
        if key:
            result["diet"] = self.diet_map[key]

        key = _find_best_match(disease, self.precaution_map)
        if key:
            result["precautions"] = self.precaution_map[key]

        key = _find_best_match(disease, self.workout_map)
        if key:
            result["workout"] = self.workout_map[key]

        # Fallbacks
        if not result["description"]:
            result["description"] = f"Please consult a licensed medical professional for information about {disease}."
        if not result["allopathic"]["medicines"]:
            result["allopathic"]["medicines"] = ["Consult a qualified doctor for prescription"]
        if not result["ayurvedic"]["herbs"]:
            result["ayurvedic"]["herbs"] = ["Consult an Ayurvedic Vaidya for personalised treatment"]
        if not result["diet"]:
            result["diet"] = ["Balanced home-cooked meals", "2–3L water daily", "Avoid fried/processed food"]
        if not result["precautions"]:
            result["precautions"] = ["Consult a healthcare professional", "Rest adequately"]
        if not result["workout"]:
            result["workout"] = ["Light walking 30 min/day", "Gentle Yoga + Pranayama"]

        return result

    def get_medicine_comparison(self, disease: str) -> dict:
        """Side-by-side allopathic vs ayurvedic comparison."""
        rec = self.get_recommendations(disease)
        return {
            "disease":     disease,
            "allopathic":  rec["allopathic"],
            "ayurvedic":   rec["ayurvedic"],
            "disclaimer":  "⚠️ Always consult a qualified doctor. Ayurvedic remedies are complementary — never replace prescribed medicines without medical supervision."
        }

    def get_all_diseases(self) -> list:
        all_keys = (
            set(self.allopathic_map.keys()) |
            set(self.ayurvedic_map.keys()) |
            set(self.desc_map.keys())
        )
        return sorted(list(all_keys))


# ─── Quick test ───
if __name__ == "__main__":
    rec = RecommendationEngine()
    print(f"\nTotal diseases in system: {len(rec.get_all_diseases())}")

    for test in ["Malaria", "Diabetes", "Dengue", "Psoriasis", "Fungal infection"]:
        r = rec.get_recommendations(test)
        print(f"\n{'═'*55}")
        print(f"  Disease   : {r['disease']}")
        print(f"  ALLOPATHIC: {r['allopathic']['medicines'][:3]} | {r['allopathic']['source']}")
        print(f"  Dosage    : {r['allopathic']['dosage'][:70]}")
        print(f"  Doctor    : {r['allopathic']['doctor_type']}")
        print(f"  AYURVEDIC : {r['ayurvedic']['herbs'][:3]} | {r['ayurvedic']['source']}")
        print(f"  Remedies  : {r['ayurvedic']['remedies'][:2]}")
        print(f"  Yoga      : {r['ayurvedic']['yoga'][:2]}")