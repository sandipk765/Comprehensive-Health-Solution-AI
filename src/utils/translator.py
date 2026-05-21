# =============================================================================
# src/utils/translator.py — English ↔ Marathi Translator
# =============================================================================
# Priority order:
#   1. Static dictionary (instant, offline, zero API calls)
#   2. deep-translator GoogleTranslator (online fallback for unknown terms)
#   3. Return original text unchanged (safe fallback)
#
# The static dictionary covers ALL disease names, symptom names, UI labels,
# risk levels, medicine terms, and recommendation keywords used in this app.
# =============================================================================

# =============================================================================
# STATIC DICTIONARY  — English → Marathi
# =============================================================================

STATIC_EN_MR: dict[str, str] = {

    # ── Diseases ───────────────────────────────────────────────────────────────
    "Malaria"                   : "मलेरिया",
    "Dengue"                    : "डेंग्यू",
    "Tuberculosis"              : "क्षयरोग",
    "Diabetes"                  : "मधुमेह",
    "Hypertension"              : "उच्च रक्तदाब",
    "Pneumonia"                 : "न्यूमोनिया",
    "Typhoid"                   : "विषमज्वर",
    "Fungal infection"          : "बुरशीजन्य संसर्ग",
    "Acne"                      : "पुरळ",
    "Migraine"                  : "मायग्रेन",
    "Heart attack"              : "हृदयविकाराचा झटका",
    "Allergy"                   : "ॲलर्जी",
    "Asthma"                    : "दमा",
    "Arthritis"                 : "संधिवात",
    "Psoriasis"                 : "सोरायसिस",
    "Jaundice"                  : "कावीळ",
    "AIDS"                      : "एड्स",
    "Chicken pox"               : "कांजण्या",
    "Common Cold"               : "सर्दी",
    "Influenza"                 : "इन्फ्लूएन्झा",
    "Bronchitis"                : "श्वासनलिकेचा दाह",
    "Urinary tract infection"   : "मूत्रमार्गाचा संसर्ग",
    "Gastroenteritis"           : "जठरांत्रशोथ",
    "Hypo/hyperthyroidism"      : "थायरॉईड विकार",
    "Sinusitis"                 : "सायनसायटिस",
    "Anemia"                    : "अशक्तपणा",
    "Hepatitis B"               : "हेपेटायटिस बी",
    "Chickenpox"                : "कांजण्या",
    "Dengue fever"              : "डेंग्यू ताप",
    "Heart disease"             : "हृदयरोग",
    "Kidney disease"            : "मूत्रपिंड रोग",
    "Liver disease"             : "यकृत रोग",
    "Paralysis"                 : "अर्धांगवायू",
    "Cervical spondylosis"      : "मानेचा स्पॉन्डिलोसिस",
    "Drug reaction"             : "औषध प्रतिक्रिया",
    "Gastroesophageal reflux"   : "जठर अन्ननलिका ओहोटी",
    "Peptic ulcer"              : "पोटातील व्रण",
    "Hypothyroidism"            : "थायरॉईड कमतरता",
    "Hyperthyroidism"           : "अतिसक्रिय थायरॉईड",
    "Osteoarthritis"            : "अस्थिसंधिवात",
    "Rheumatoid arthritis"      : "संधिवाताचा रोग",
    "Varicose veins"            : "वैरिकोज नसा",
    "Impetigo"                  : "त्वचेचा संसर्ग",
    "Eczema"                    : "इसब",

    # ── Symptoms ───────────────────────────────────────────────────────────────
    "fever"                     : "ताप",
    "headache"                  : "डोकेदुखी",
    "cough"                     : "खोकला",
    "fatigue"                   : "थकवा",
    "nausea"                    : "मळमळ",
    "vomiting"                  : "उलटी",
    "diarrhoea"                 : "जुलाब",
    "diarrhea"                  : "जुलाब",
    "rash"                      : "पुरळ",
    "itching"                   : "खाज",
    "chest_pain"                : "छातीत दुखणे",
    "chest pain"                : "छातीत दुखणे",
    "joint_pain"                : "सांधेदुखी",
    "joint pain"                : "सांधेदुखी",
    "back_pain"                 : "पाठदुखी",
    "back pain"                 : "पाठदुखी",
    "dizziness"                 : "चक्कर येणे",
    "loss_of_appetite"          : "भूक न लागणे",
    "loss of appetite"          : "भूक न लागणे",
    "sweating"                  : "घाम येणे",
    "breathlessness"            : "श्वास घेण्यास त्रास",
    "shortness of breath"       : "श्वास घेण्यास त्रास",
    "high_fever"                : "तीव्र ताप",
    "high fever"                : "तीव्र ताप",
    "weight_loss"               : "वजन कमी होणे",
    "weight loss"               : "वजन कमी होणे",
    "abdominal_pain"            : "पोटदुखी",
    "abdominal pain"            : "पोटदुखी",
    "stiff_neck"                : "मानेची कडकपणा",
    "skin_rash"                 : "त्वचेवर पुरळ",
    "runny_nose"                : "वाहणारे नाक",
    "cold"                      : "सर्दी",
    "sore_throat"               : "घसा दुखणे",
    "muscle_weakness"           : "स्नायू कमकुवतपणा",
    "swollen_lymph_nodes"       : "सुजलेल्या लसिका ग्रंथी",
    "yellowing_of_skin"         : "त्वचा पिवळी पडणे",

    # ── Risk levels ────────────────────────────────────────────────────────────
    "Low"                       : "कमी",
    "Medium"                    : "मध्यम",
    "High"                      : "जास्त",
    "Unknown"                   : "अज्ञात",
    "LOW"                       : "कमी",
    "MEDIUM"                    : "मध्यम",
    "HIGH"                      : "जास्त",

    # ── Medicine & treatment terms ─────────────────────────────────────────────
    "Disease"                   : "रोग",
    "Symptoms"                  : "लक्षणे",
    "Medicines"                 : "औषधे",
    "Allopathic"                : "अ‍ॅलोपॅथिक",
    "Ayurvedic"                 : "आयुर्वेदिक",
    "Diet"                      : "आहार",
    "Precautions"               : "काळजी",
    "Workout"                   : "व्यायाम",
    "Risk Level"                : "जोखीम पातळी",
    "Prediction"                : "अंदाज",
    "Consult a doctor"          : "डॉक्टरांचा सल्ला घ्या",
    "Health Report"             : "आरोग्य अहवाल",
    "Emergency"                 : "आपत्कालीन",
    "Patient Name"              : "रुग्णाचे नाव",
    "Report"                    : "अहवाल",
    "Dosage"                    : "डोस",
    "Side Effects"              : "दुष्परिणाम",
    "Home Remedies"             : "घरगुती उपाय",
    "Herbs"                     : "औषधी वनस्पती",
    "Yoga"                      : "योग",
    "Doctor"                    : "डॉक्टर",
    "Specialist"                : "तज्ञ",
    "Dermatologist"             : "त्वचारोगतज्ञ",
    "Cardiologist"              : "हृदयरोगतज्ञ",
    "General Physician"         : "सामान्य चिकित्सक",
    "Pulmonologist"             : "फुफ्फुसतज्ञ",
    "Gastroenterologist"        : "जठरांत्रशास्त्रज्ञ",
    "Neurologist"               : "मज्जासंस्थातज्ञ",
    "Diabetologist"             : "मधुमेहतज्ञ",
    "Rheumatologist"            : "संधिवाततज्ञ",
    "Endocrinologist"           : "अंतःस्रावशास्त्रज्ञ",
    "Nephrologist"              : "मूत्रपिंडतज्ञ",
    "Description"               : "वर्णन",
    "Recommendation"            : "शिफारस",
    "Recommendations"           : "शिफारसी",
    "Treatment"                 : "उपचार",
    "Diagnosis"                 : "निदान",

    # ── Common UI ──────────────────────────────────────────────────────────────
    "Confidence"                : "आत्मविश्वास",
    "Analysis"                  : "विश्लेषण",
    "Predict"                   : "अंदाज वर्तवा",
    "Select"                    : "निवडा",
    "Search"                    : "शोधा",
    "Download"                  : "डाउनलोड",
    "Generate"                  : "तयार करा",
    "Save"                      : "जतन करा",
    "Error"                     : "त्रुटी",
    "Success"                   : "यश",
    "Warning"                   : "इशारा",
    "Loading"                   : "लोड होत आहे",
    "Please wait"               : "कृपया थांबा",
    "No data found"             : "डेटा आढळला नाही",
    "Not available"             : "उपलब्ध नाही",
    "Yes"                       : "होय",
    "No"                        : "नाही",
    "Male"                      : "पुरुष",
    "Female"                    : "महिला",
    "Other"                     : "इतर",
    "Age"                       : "वय",
    "Gender"                    : "लिंग",
    "Name"                      : "नाव",
    "Date"                      : "तारीख",
    "Time"                      : "वेळ",
    "Language"                  : "भाषा",
}

# Reverse dictionary: Marathi → English (auto-generated)
STATIC_MR_EN: dict[str, str] = {v: k for k, v in STATIC_EN_MR.items()}


# =============================================================================
# Translator class
# =============================================================================

class Translator:
    """
    Translates text between English and Marathi.

    Priority:
      1. Static dictionary (instant, no network)
      2. deep-translator GoogleTranslator (requires internet)
      3. Original text (safe fallback)
    """

    def __init__(self):
        self._google       = None
        self._google_tried = False

    def _get_google(self):
        """Lazy-load GoogleTranslator only when actually needed."""
        if self._google_tried:
            return self._google
        self._google_tried = True
        try:
            from deep_translator import GoogleTranslator
            self._google = GoogleTranslator
        except ImportError:
            try:
                from googletrans import Translator as GT
                # Wrap googletrans to match deep_translator interface
                class _Wrapper:
                    def __init__(self):
                        self._t = GT()
                    def translate(self, text, source="en", target="mr"):
                        return self._t.translate(text, src=source, dest=target).text
                self._google = _Wrapper
            except ImportError:
                pass
        return self._google

    # ── Core translate method ──────────────────────────────────────────────────

    def translate(self, text: str, target_lang: str = "en",
                  source_lang: str = "en") -> str:
        """
        Translate *text* to *target_lang*.

        Parameters
        ----------
        text        : Text to translate
        target_lang : "en" or "mr"
        source_lang : "en" or "mr"
        """
        if not text or not isinstance(text, str):
            return text
        if target_lang == source_lang:
            return text

        # 1. Static dictionary lookup
        if target_lang == "mr":
            if text in STATIC_EN_MR:
                return STATIC_EN_MR[text]
        elif target_lang == "en":
            if text in STATIC_MR_EN:
                return STATIC_MR_EN[text]

        # 2. Google Translate fallback
        google = self._get_google()
        if google:
            try:
                # deep_translator interface
                if hasattr(google, "__call__") and not isinstance(google, type):
                    return google.translate(text, source=source_lang, target=target_lang)
                else:
                    return google(source=source_lang, target=target_lang).translate(text)
            except Exception:
                pass

        # 3. Original text unchanged
        return text

    # ── Convenience methods ───────────────────────────────────────────────────

    def to_marathi(self, text: str) -> str:
        """Translate English → Marathi."""
        return self.translate(text, target_lang="mr", source_lang="en")

    def to_english(self, text: str) -> str:
        """Translate Marathi → English."""
        return self.translate(text, target_lang="en", source_lang="mr")

    def translate_list(self, items: list, target_lang: str = "en") -> list:
        """Translate a list of strings."""
        return [self.translate(str(i), target_lang) for i in items]

    def translate_dict_values(self, d: dict, target_lang: str = "en") -> dict:
        """Translate all string values in a flat dict."""
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                out[k] = self.translate(v, target_lang)
            elif isinstance(v, list):
                out[k] = self.translate_list(v, target_lang)
            else:
                out[k] = v
        return out


# =============================================================================
# Module-level singleton
# =============================================================================
translator = Translator()


# =============================================================================
# Quick test
# =============================================================================
if __name__ == "__main__":
    t = Translator()
    tests = [
        "Malaria", "fever", "High", "Health Report",
        "Consult a doctor", "Diabetes", "Diet", "Side Effects",
    ]
    print("\n  English → Marathi")
    print("  " + "-"*40)
    for word in tests:
        print(f"  {word:<25} → {t.to_marathi(word)}")