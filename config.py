"""
Comprehensive Health Solution AI — config.py (FINAL FIXED)
All paths, constants, and settings in one place.
"""

import os

# ===============================
# BASE PATHS
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "data", "models")

# ===============================
# RAW DATA (INPUT)
# ===============================

# Engine 1
DATASET_CSV = os.path.join(DATA_RAW_DIR, "dataset.csv")
SYMPTOM_SEVERITY = os.path.join(DATA_RAW_DIR, "Symptom-severity.csv")
SYMPTOM_DESC = os.path.join(DATA_RAW_DIR, "symptom_Description.csv")
SYMPTOM_PRECAUTION = os.path.join(DATA_RAW_DIR, "symptom_precaution.csv")

# Engine 2
AI_HEALTH_CSV = os.path.join(DATA_RAW_DIR, "AI_Health_2026.csv")

# Engine 3
WEATHER_CSV = os.path.join(DATA_RAW_DIR, "Weather-related disease prediction.csv")

# Engine 4
SYMPTOM2DISEASE_CSV = os.path.join(DATA_RAW_DIR, "Symptom2Disease.csv")

# Recommendation datasets
DESCRIPTION_CSV = os.path.join(DATA_RAW_DIR, "description.csv")
MEDICATIONS_CSV = os.path.join(DATA_RAW_DIR, "medications.csv")
DIETS_CSV = os.path.join(DATA_RAW_DIR, "diets.csv")
PRECAUTIONS_CSV = os.path.join(DATA_RAW_DIR, "precautions.csv")
WORKOUT_CSV = os.path.join(DATA_RAW_DIR, "workout.csv")

# Medicine datasets
ALLOPATHIC_CSV = os.path.join(DATA_RAW_DIR, "allopathic_medicines.csv")
AYURVEDIC_CSV = os.path.join(DATA_RAW_DIR, "ayurvedic_medicines.csv")

# Images
IMAGES_TRAIN_DIR = os.path.join(DATA_RAW_DIR, "symptom_images", "train")
IMAGES_VAL_DIR = os.path.join(DATA_RAW_DIR, "symptom_images", "Val")
IMAGES_TEST_DIR = os.path.join(DATA_RAW_DIR, "symptom_images", "test")

# Nutrition
NUTRITION_CSV = os.path.join(
    DATA_RAW_DIR, "nutrition", "Personalized_Diet_Recommendations.csv"
)

# ===============================
# PROCESSED DATA (PKL FILES)
# ===============================

E1_FEATURES_PKL = os.path.join(DATA_PROCESSED_DIR, "engine1_features.pkl")
E1_LABELS_PKL = os.path.join(DATA_PROCESSED_DIR, "engine1_labels.pkl")

E2_FEATURES_PKL = os.path.join(DATA_PROCESSED_DIR, "engine2_features.pkl")
E2_LABELS_PKL = os.path.join(DATA_PROCESSED_DIR, "engine2_labels.pkl")

E3_FEATURES_PKL = os.path.join(DATA_PROCESSED_DIR, "engine3_features.pkl")
E3_LABELS_PKL = os.path.join(DATA_PROCESSED_DIR, "engine3_labels.pkl")

E4_FEATURES_PKL = os.path.join(DATA_PROCESSED_DIR, "engine4_features.pkl")
E4_LABELS_PKL = os.path.join(DATA_PROCESSED_DIR, "engine4_labels.pkl")

# ===============================
# MODEL OUTPUT PATHS
# ===============================

E1_MODEL_PKL = os.path.join(MODELS_DIR, "engine1_rf_model.pkl")
E1_ENCODER_PKL = os.path.join(MODELS_DIR, "engine1_label_encoder.pkl")

E2_MODEL_PKL = os.path.join(MODELS_DIR, "engine2_xgb_model.pkl")
E2_SCALER_PKL = os.path.join(MODELS_DIR, "engine2_scaler.pkl")
E2_ENCODER_PKL = os.path.join(MODELS_DIR, "engine2_encoders.pkl")

E3_MODEL_PKL = os.path.join(MODELS_DIR, "engine3_lgbm_model.pkl")
E3_SCALER_PKL = os.path.join(MODELS_DIR, "engine3_scaler.pkl")
E3_ENCODER_PKL = os.path.join(MODELS_DIR, "engine3_label_encoder.pkl")

E4_MODEL_PKL = os.path.join(MODELS_DIR, "engine4_nb_model.pkl")
E4_TFIDF_PKL = os.path.join(MODELS_DIR, "engine4_tfidf.pkl")
E4_ENCODER_PKL = os.path.join(MODELS_DIR, "engine4_label_encoder.pkl")

CNN_MODEL_PATH = os.path.join(MODELS_DIR, "cnn_skin_model.keras")

# ===============================
# COMPATIBILITY FIX
# ===============================

# Features + Labels (for training script)
E1_FEATURES = E1_FEATURES_PKL
E1_LABELS = E1_LABELS_PKL

E2_FEATURES = E2_FEATURES_PKL
E2_LABELS = E2_LABELS_PKL

E3_FEATURES = E3_FEATURES_PKL
E3_LABELS = E3_LABELS_PKL

E4_FEATURES = E4_FEATURES_PKL
E4_LABELS = E4_LABELS_PKL

# Models
E1_MODEL = E1_MODEL_PKL
E2_MODEL = E2_MODEL_PKL
E3_MODEL = E3_MODEL_PKL
E4_MODEL = E4_MODEL_PKL

# ===============================
# MODEL METADATA PATHS
# ===============================
E1_META = os.path.join(MODELS_DIR, "engine1_metadata.pkl")
E2_META = os.path.join(MODELS_DIR, "engine2_metadata.pkl")
E3_META = os.path.join(MODELS_DIR, "engine3_metadata.pkl")
E4_META = os.path.join(MODELS_DIR, "engine4_metadata.pkl")

# Optional: Store metadata content if needed for other parts of the app
E1_META_CONTENT = {
    "model_type": "RandomForest",
    "description": "Symptom → Disease classifier (41 diseases)",
}
E2_META_CONTENT = {
    "model_type": "XGBoost",
    "classes": ["High", "Medium", "Low"],
    "description": "Health risk level predictor",
}
E3_META_CONTENT = {
    "model_type": "LightGBM",
    "description": "Weather-based disease predictor (11 diseases)",
}
E4_META_CONTENT = {
    "model_type": "LinearSVC",
    "description": "TF‑IDF + SVM text classifier (24 diseases)",
}

# ===============================
# CONSTANTS
# ===============================

E2_NUMERICAL_COLS = [
    "Age",
    "BMI",
    "Heart_Rate",
    "Resting_Heart_Rate",
    "Blood_Oxygen",
    "Steps_Per_Day",
    "Sleep_Hours",
    "Stress_Level",
    "Calories_Burned",
]

E2_CAT_COLS = ["Gender", "Activity_Level", "Smoking", "Alcohol"]
E2_CATEGORICAL_COLS = ["Gender", "Activity_Level", "Smoking", "Alcohol"]

CNN_MODEL = CNN_MODEL_PATH

# Aliases for CNN training script
IMG_TRAIN = IMAGES_TRAIN_DIR
IMG_VAL = IMAGES_VAL_DIR
IMG_TEST = IMAGES_TEST_DIR

# CNN hyperparameters
CNN_IMG_SIZE = 224
CNN_BATCH_SIZE = 32
CNN_EPOCHS = 20

E2_TARGET_COL = "Health_Risk"
E3_TARGET_COL = "prognosis"
E4_TEXT_COL = "text"
E4_LABEL_COL = "label"

E4_MAX_FEATURES = 5000

CNN_CLASS_NAMES = ["acne", "eczema", "fever_blister", "psoriasis", "rash"]

# CNN Model constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 40
NUM_CLASSES = 5
MODEL_DIR = MODELS_DIR
IMAGE_DATA_DIR = os.path.join(DATA_RAW_DIR, "symptom_images")

# ===============================
# CNN CLASS MAPPING
# ===============================
CNN_CLASS_MAPPING = {
    "acne": "Acne and Rosacea Photos",
    "eczema": "Eczema Photos",
    "fever_blister": "Herpes",
    "psoriasis": "Psoriasis pictures Lichen Planus and related diseases",
    "rash": "Urticaria Hives",
}

# ===============================
# UI SETTINGS
# ===============================

APP_TITLE = "Comprehensive Health Solution AI"
APP_ICON = "🧠"
THEME_COLOR = "#00FFB2"
DANGER_COLOR = "#FF3B6B"
WARNING_COLOR = "#FFB800"
BG_COLOR = "#070710"
CARD_BG = "#0E0E1A"

# ===============================
# REPORT SETTINGS
# ===============================

REPORTS_DIR = os.path.join(BASE_DIR, "data", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)   # auto-create folder on import

# ===============================
# ALIASES
# ===============================

CNN_CLASSES = CNN_CLASS_NAMES