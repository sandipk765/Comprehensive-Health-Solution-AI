"""
EMERGENCY AGENT — Critical Condition Detection
================================================
Detects life-threatening conditions from:
  - Predicted disease names
  - Vital signs (blood oxygen, heart rate, stress)
  - Symptom severity scores
Raises alerts and provides emergency contact info.
"""


class EmergencyAgent:

    CRITICAL_DISEASES = {
        "Heart attack":                  "🚨 CARDIAC EMERGENCY — Call ambulance immediately. Do NOT drive yourself.",
        "Paralysis (brain hemorrhage)":  "🚨 STROKE EMERGENCY — Every minute counts. Call 112 NOW.",
        "Sepsis":                        "🚨 SEPSIS — Life-threatening infection. Needs immediate ICU care.",
        "Tuberculosis":                  "⚠️ TB detected — Infectious. Isolate and seek specialist care today.",
        "AIDS":                          "⚠️ HIV/AIDS — Requires immediate ART consultation.",
        "Dengue":                        "⚠️ Dengue — Monitor platelet count daily. Seek hospital if below 50k.",
        "Malaria":                       "⚠️ Malaria — Start antimalarials within 24 hours.",
        "Hepatitis B":                   "⚠️ Hepatitis B — Avoid alcohol. See hepatologist immediately.",
        "Hepatitis C":                   "⚠️ Hepatitis C — Antiviral treatment needed. See hepatologist.",
        "Hepatitis D":                   "⚠️ Hepatitis D — Serious complication of HBV. Immediate specialist care.",
        "Pneumonia":                     "⚠️ Pneumonia — May require hospitalisation. See doctor today.",
        "Alcoholic hepatitis":           "⚠️ Alcoholic hepatitis — Stop alcohol IMMEDIATELY. Liver failure risk.",
        "Hypoglycemia":                  "🚨 LOW BLOOD SUGAR — Take glucose/sugar immediately. Call doctor.",
    }

    VITAL_THRESHOLDS = [
        ("Blood_Oxygen",  "<", 90,  "🚨 CRITICAL: SpO2 below 90% — possible respiratory failure. Seek emergency care NOW."),
        ("Blood_Oxygen",  "<", 94,  "⚠️ WARNING: SpO2 below 94% — low oxygen. Monitor closely, see doctor today."),
        ("Heart_Rate",    ">", 150, "🚨 ALERT: Heart rate above 150 bpm — possible tachycardia. Seek emergency care."),
        ("Heart_Rate",    "<", 40,  "🚨 ALERT: Heart rate below 40 bpm — possible bradycardia. Seek emergency care."),
        ("Heart_Rate",    ">", 100, "⚠️ WARNING: Resting HR above 100 bpm — consult a cardiologist."),
        ("Stress_Level",  ">", 9,   "⚠️ EXTREME STRESS — risk of anxiety crisis. Seek mental health support immediately."),
        ("BMI",           ">", 40,  "⚠️ SEVERE OBESITY — high risk of cardiovascular disease. See specialist."),
    ]

    EMERGENCY_CONTACTS = {
        "India Emergency":    "112",
        "Ambulance (India)":  "108",
        "Health Helpline":    "104",
        "Mental Health":      "iCall: 9152987821",
        "Poison Control":     "1800-116-117",
    }

    def check(self,
              predicted_disease: str = None,
              vitals: dict = None,
              severity_score: int = 0) -> dict:
        """
        Run all emergency checks.
        Returns full alert report.
        """
        alerts        = []
        is_emergency  = False
        level         = "normal"   # normal / warning / critical

        # ── Disease check ──
        if predicted_disease:
            for disease_key, message in self.CRITICAL_DISEASES.items():
                if disease_key.lower() in predicted_disease.lower():
                    alerts.append(message)
                    if "🚨" in message:
                        is_emergency = True
                        level        = "critical"
                    elif level != "critical":
                        level = "warning"

        # ── Vital signs check ──
        if vitals:
            for col, op, threshold, message in self.VITAL_THRESHOLDS:
                val = vitals.get(col)
                if val is None:
                    continue
                triggered = (
                    (op == "<" and float(val) < threshold) or
                    (op == ">" and float(val) > threshold)
                )
                if triggered:
                    alerts.append(message)
                    if "🚨" in message:
                        is_emergency = True
                        level        = "critical"
                    elif level != "critical":
                        level = "warning"

        # ── Severity score check ──
        if severity_score >= 30:
            alerts.append(
                "⚠️ HIGH TOTAL SYMPTOM SEVERITY — multiple serious symptoms present. "
                "Seek medical evaluation today."
            )
            if level == "normal":
                level = "warning"

        # Deduplicate
        alerts = list(dict.fromkeys(alerts))

        return {
            "is_emergency":      is_emergency,
            "level":             level,        # normal / warning / critical
            "alerts":            alerts,
            "alert_count":       len(alerts),
            "emergency_contacts": self.EMERGENCY_CONTACTS,
            "advice": (
                "🆘 Call 112 immediately and do NOT wait."
                if is_emergency else
                "Please consult a qualified doctor soon."
                if level == "warning" else
                "No critical conditions detected. Stay monitored."
            )
        }