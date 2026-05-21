"""
Data Cleaning Script

"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np

# Paths
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROCESSED, exist_ok=True)

# Helper functions
def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def load(filename):
    path = os.path.join(RAW, filename)
    if not os.path.exists(path):
        print(f"  WARNING: File not found: {filename}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    print(f"  Loaded: {filename:45s} -> {df.shape[0]:5d} rows x {df.shape[1]:2d} cols")
    return df

def save(df, filename):
    path = os.path.join(PROCESSED, filename)
    df.to_csv(path, index=False)
    print(f"  Saved: {filename:45s} -> {df.shape[0]:5d} rows x {df.shape[1]:2d} cols")

def clean_text_columns(df, text_cols):
    """Clean text columns: strip whitespace, title case, handle missing."""
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace('nan', np.nan)
            df[col] = df[col].replace('None', np.nan)
    return df

# ============================================================
# STEP 1 - Load all datasets
# ============================================================
section("STEP 1 - Loading All Datasets")

ds         = load("dataset.csv")
severity   = load("Symptom-severity.csv")
sym_desc   = load("symptom_Description.csv")
sym_prec   = load("symptom_precaution.csv")
ai_health  = load("AI_Health_2026.csv")
weather    = load("Weather-related disease prediction.csv")
s2d        = load("Symptom2Disease.csv")
desc       = load("description.csv")
meds       = load("medications.csv")
diets      = load("diets.csv")
precs      = load("precautions.csv")
workout    = load("workout.csv")

# ============================================================
# STEP 2 - Clean dataset.csv (Symptom Checker Data)
# ============================================================
section("STEP 2 - Cleaning dataset.csv")

if not ds.empty:
    original_shape = ds.shape
    
    # Clean text columns
    text_cols = ['Disease'] + [c for c in ds.columns if c.startswith('Symptom_')]
    ds = clean_text_columns(ds, text_cols)
    
    # Standardize disease names (title case)
    ds['Disease'] = ds['Disease'].str.title()
    
    # Fill missing symptoms with 'None'
    symptom_cols = [c for c in ds.columns if c.startswith('Symptom_')]
    for col in symptom_cols:
        ds[col] = ds[col].fillna('None')
        ds[col] = ds[col].replace('', 'None')
    
    # Remove duplicate rows
    before = len(ds)
    ds = ds.drop_duplicates()
    after = len(ds)
    print(f"  Removed {before - after} duplicate rows")
    
    save(ds, "dataset_cleaned.csv")
    print(f"  Cleaned dataset.csv: {original_shape[0]} -> {len(ds)} rows")

# ============================================================
# STEP 3 - Clean Symptom-severity.csv
# ============================================================
section("STEP 3 - Cleaning Symptom-severity.csv")

if not severity.empty:
    # Clean text
    severity = clean_text_columns(severity, ['Symptom', 'Disease'])
    
    # Ensure weight is numeric
    severity['weight'] = pd.to_numeric(severity['weight'], errors='coerce')
    
    # Fill missing weights with median
    median_weight = severity['weight'].median()
    severity['weight'] = severity['weight'].fillna(median_weight)
    
    # Remove duplicates
    severity = severity.drop_duplicates()
    
    save(severity, "symptom_severity_cleaned.csv")
    print(f"  Cleaned Symptom-severity.csv")

# ============================================================
# STEP 4 - Clean symptom_Description.csv
# ============================================================
section("STEP 4 - Cleaning symptom_Description.csv")

if not sym_desc.empty:
    sym_desc = clean_text_columns(sym_desc, sym_desc.columns.tolist())
    sym_desc = sym_desc.drop_duplicates()
    save(sym_desc, "symptom_description_cleaned.csv")
    print(f"  Cleaned symptom_Description.csv")

# ============================================================
# STEP 5 - Clean symptom_precaution.csv
# ============================================================
section("STEP 5 - Cleaning symptom_precaution.csv")

if not sym_prec.empty:
    # Clean text columns
    all_cols = sym_prec.columns.tolist()
    sym_prec = clean_text_columns(sym_prec, all_cols)
    
    # Fill missing precautions with 'None'
    for col in sym_prec.columns:
        if 'Precaution' in col:
            sym_prec[col] = sym_prec[col].fillna('None')
    
    # Remove duplicates
    sym_prec = sym_prec.drop_duplicates()
    
    save(sym_prec, "symptom_precaution_cleaned.csv")
    print(f"  Cleaned symptom_precaution.csv")

# ============================================================
# STEP 6 - Clean AI_Health_2026.csv
# ============================================================
section("STEP 6 - Cleaning AI_Health_2026.csv")

if not ai_health.empty:
    # Clean text columns
    text_cols = ['Gender', 'Health_Risk']
    ai_health = clean_text_columns(ai_health, text_cols)
    
    # Ensure numeric columns are numeric
    num_cols = ['Age', 'BMI', 'Heart_Rate', 'Blood_Oxygen', 
                'Steps_Per_Day', 'Sleep_Hours', 'Stress_Level', 'Calories_Burned']
    for col in num_cols:
        if col in ai_health.columns:
            ai_health[col] = pd.to_numeric(ai_health[col], errors='coerce')
    
    # Fill missing values with median for numeric columns
    for col in num_cols:
        if col in ai_health.columns:
            ai_health[col] = ai_health[col].fillna(ai_health[col].median())
    
    # Remove outliers (simpleIQR method for Age, BMI)
    for col in ['Age', 'BMI']:
        if col in ai_health.columns:
            Q1 = ai_health[col].quantile(0.25)
            Q3 = ai_health[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            before = len(ai_health)
            ai_health = ai_health[(ai_health[col] >= lower) & (ai_health[col] <= upper)]
            print(f"  Removed {before - len(ai_health)} outliers in {col}")
    
    # Remove duplicates
    before = len(ai_health)
    ai_health = ai_health.drop_duplicates()
    print(f"  Removed {before - len(ai_health)} duplicate rows")
    
    save(ai_health, "ai_health_cleaned.csv")
    print(f"  Cleaned AI_Health_2026.csv")

# ============================================================
# STEP 7 - Clean Weather-related disease prediction.csv
# ============================================================
section("STEP 7 - Cleaning Weather-related disease prediction.csv")

if not weather.empty:
    # Clean text columns
    text_cols = ['prognosis']
    weather = clean_text_columns(weather, text_cols)
    
    # Ensure numeric columns are numeric
    num_cols = ['Temperature (C)', 'Humidity', 'Wind Speed (km/h)']
    for col in num_cols:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')
    
    # Fill missing with median
    for col in num_cols:
        if col in weather.columns:
            weather[col] = weather[col].fillna(weather[col].median())
    
    # Standardize disease names
    weather['prognosis'] = weather['prognosis'].str.title()
    
    # Remove duplicates
    before = len(weather)
    weather = weather.drop_duplicates()
    print(f"  Removed {before - len(weather)} duplicate rows")
    
    save(weather, "weather_disease_cleaned.csv")
    print(f"  Cleaned Weather-related disease prediction.csv")

# ============================================================
# STEP 8 - Clean Symptom2Disease.csv (NLP Dataset)
# ============================================================
section("STEP 8 - Cleaning Symptom2Disease.csv")

if not s2d.empty:
    # Remove unnamed column
    if 'Unnamed: 0' in s2d.columns:
        s2d = s2d.drop(columns=['Unnamed: 0'])
    
    # Clean text
    s2d = clean_text_columns(s2d, ['text', 'label'])
    
    # Standardize labels
    s2d['label'] = s2d['label'].str.lower().str.strip()
    
    # Clean text (lowercase, remove extra spaces)
    s2d['text'] = s2d['text'].str.lower().str.strip()
    s2d['text'] = s2d['text'].str.replace(r'\s+', ' ', regex=True)
    
    # Remove duplicates
    before = len(s2d)
    s2d = s2d.drop_duplicates()
    print(f"  Removed {before - len(s2d)} duplicate rows")
    
    save(s2d, "symptom2disease_cleaned.csv")
    print(f"  Cleaned Symptom2Disease.csv")

# ============================================================
# STEP 9 - Clean description.csv
# ============================================================
section("STEP 9 - Cleaning description.csv")

if not desc.empty:
    desc = clean_text_columns(desc, desc.columns.tolist())
    desc = desc.drop_duplicates()
    save(desc, "description_cleaned.csv")
    print(f"  Cleaned description.csv")

# ============================================================
# STEP 10 - Clean medications.csv
# ============================================================
section("STEP 10 - Cleaning medications.csv")

if not meds.empty:
    meds = clean_text_columns(meds, meds.columns.tolist())
    meds = meds.drop_duplicates()
    save(meds, "medications_cleaned.csv")
    print(f"  Cleaned medications.csv")

# ============================================================
# STEP 11 - Clean diets.csv
# ============================================================
section("STEP 11 - Cleaning diets.csv")

if not diets.empty:
    diets = clean_text_columns(diets, diets.columns.tolist())
    diets = diets.drop_duplicates()
    save(diets, "diets_cleaned.csv")
    print(f"  Cleaned diets.csv")

# ============================================================
# STEP 12 - Clean precautions.csv
# ============================================================
section("STEP 12 - Cleaning precautions.csv")

if not precs.empty:
    precs = clean_text_columns(precs, precs.columns.tolist())
    precs = precs.drop_duplicates()
    save(precs, "precautions_cleaned.csv")
    print(f"  Cleaned precautions.csv")

# ============================================================
# STEP 13 - Clean workout.csv
# ============================================================
section("STEP 13 - Cleaning workout.csv")

if not workout.empty:
    workout = clean_text_columns(workout, workout.columns.tolist())
    workout = workout.drop_duplicates()
    save(workout, "workout_cleaned.csv")
    print(f"  Cleaned workout.csv")

# ============================================================
# STEP 14 - Summary
# ============================================================
section("STEP 14 - Data Cleaning Summary")

print("\n  +--------------------------------------------------------+")
print("  |  CLEANED DATASET            ORIGINAL   CLEANED          |")
print("  +--------------------------------------------------------+")

# List all cleaned files
cleaned_files = [
    ("dataset_cleaned.csv", ds),
    ("symptom_severity_cleaned.csv", severity),
    ("symptom_description_cleaned.csv", sym_desc),
    ("symptom_precaution_cleaned.csv", sym_prec),
    ("ai_health_cleaned.csv", ai_health),
    ("weather_disease_cleaned.csv", weather),
    ("symptom2disease_cleaned.csv", s2d),
    ("description_cleaned.csv", desc),
    ("medications_cleaned.csv", meds),
    ("diets_cleaned.csv", diets),
    ("precautions_cleaned.csv", precs),
    ("workout_cleaned.csv", workout),
]

for name, df in cleaned_files:
    rows = len(df) if not df.empty else 0
    print(f"  |  {name:30s}  {rows:6d}   {rows:6d}        |")

print("  +--------------------------------------------------------+")
print(f"\n  [INFO] All cleaned datasets saved to: data/processed/")
print(f"\n  [DONE] DATA CLEANING COMPLETE")
"""
DATA CLEANING — Comprehensive Health Solution AI
=================================================
Fixes ALL real issues found in the quality audit.

ISSUES FOUND AND FIXED:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 dataset.csv
   ❌ 4,616 duplicate rows          → DROPPED  (304 clean rows kept)
   ❌ "Diabetes ","Hypertension "   → STRIPPED disease trailing spaces
   ❌ " scurring"," runny_nose"     → CLEANED symptom leading spaces
   ℹ️  NaN in Symptom_4..17        → KEPT (structural — sparse format)

 AI_Health_2026.csv
   ❌ 21 impossible Blood_Oxygen    → CLIPPED to 70–100%

 Weather-related disease pred.csv
   ❌ 219 duplicate rows            → DROPPED

 symptom_precaution.csv
   ❌ 2 NaN in Precaution_3/4      → FILLED with fallback text
   ❌ Trailing spaces in strings   → STRIPPED

 Symptom2Disease.csv
   ❌ Unnamed index column         → DROPPED
   ❌ 47 duplicate text rows       → DROPPED
   ❌ Whitespace in text           → STRIPPED

 All recommendation files
   ❌ Minor string whitespace      → STRIPPED

Command: python notebooks/02_data_cleaning.py
Output : data/processed/cleaned/
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

import pandas as pd
import numpy as np

CLEAN_DIR = os.path.join(config.DATA_PROCESSED_DIR, "cleaned")
os.makedirs(CLEAN_DIR, exist_ok=True)
RAW = config.DATA_RAW_DIR


# ─── Helpers ───────────────────────────────────────────────

def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")

def strip_strings(df):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df

def fix_symptom_val(val):
    if not isinstance(val, str): return val
    return val.strip().replace(" _","_").replace("_ ","_").replace("  "," ")

def save(df, fname):
    path = os.path.join(CLEAN_DIR, fname)
    df.to_csv(path, index=False)
    print(f"  💾  Saved → data/processed/cleaned/{fname}")

def show(label, before_rows, after_rows, before_nulls=None,
         after_nulls=None, before_dups=None, after_dups=None):
    print(f"\n  {'─'*54}")
    print(f"  {label}")
    print(f"  Rows   : {before_rows:5d} → {after_rows:5d}  (removed {before_rows - after_rows})")
    if before_nulls is not None:
        print(f"  Nulls  : {before_nulls:5d} → {after_nulls:5d}")
    if before_dups is not None:
        print(f"  Dups   : {before_dups:5d} → {after_dups:5d}")


# ─── 1. dataset.csv ────────────────────────────────────────

def clean_dataset():
    section("CLEANING 1/6  —  dataset.csv")

    path = os.path.join(RAW, "dataset.csv")
    df   = pd.read_csv(path)
    r0, n0, d0 = len(df), df.isnull().sum().sum(), df.duplicated().sum()
    print(f"\n  Raw state: {r0} rows | {n0} nulls | {d0} duplicates")

    # Strip disease names
    df["Disease"] = df["Disease"].str.strip().replace({
        "Diabetes ":     "Diabetes",
        "Hypertension ": "Hypertension"
    })

    # Clean all symptom value strings
    sym_cols = [c for c in df.columns if c.startswith("Symptom_")]
    for col in sym_cols:
        df[col] = df[col].apply(fix_symptom_val)

    # Drop duplicate rows
    df = df.drop_duplicates()

    r1, d1 = len(df), df.duplicated().sum()

    # NOTE: remaining nulls in Symptom_4..17 are STRUCTURAL (sparse format)
    # Each disease has minimum 3 symptoms; columns 4-17 are NaN when unused.
    # The preprocessor binary-encodes these correctly — NaN = symptom absent.
    structural_nulls = df[sym_cols].isnull().sum().sum()
    print(f"\n  ℹ️   Structural NaN in Symptom_4..17 = {structural_nulls}")
    print(f"       These are EXPECTED — sparse wide format (min 3 syms per row)")
    print(f"       The ML preprocessor treats NaN = symptom NOT present ✅")

    show("dataset.csv", r0, r1, before_dups=d0, after_dups=d1)
    print(f"\n  ✅  Disease names (after cleaning):")
    for d in sorted(df["Disease"].unique()):
        print(f"       '{d}'")

    save(df, "dataset_clean.csv")
    return df


# ─── 2. AI_Health_2026.csv ────────────────────────────────

def clean_ai_health():
    section("CLEANING 2/6  —  AI_Health_2026.csv")

    df  = pd.read_csv(os.path.join(RAW, "AI_Health_2026.csv"))
    r0  = len(df)
    n0  = df.isnull().sum().sum()

    # Fix impossible Blood_Oxygen values (<70 or >100)
    bo_bad = ((df["Blood_Oxygen"] < 70) | (df["Blood_Oxygen"] > 100)).sum()
    df["Blood_Oxygen"] = df["Blood_Oxygen"].clip(70.0, 100.0)
    print(f"\n  🧹  Blood_Oxygen impossible values clipped  : {bo_bad}")

    # Clip BMI to plausible range
    bmi_bad = ((df["BMI"] < 10) | (df["BMI"] > 70)).sum()
    df["BMI"] = df["BMI"].clip(10.0, 70.0)
    print(f"  🧹  BMI impossible values clipped           : {bmi_bad}")

    # Clip Heart Rate
    hr_bad = ((df["Heart_Rate"] < 30) | (df["Heart_Rate"] > 220)).sum()
    df["Heart_Rate"] = df["Heart_Rate"].clip(30, 220)
    print(f"  🧹  Heart_Rate impossible values clipped    : {hr_bad}")

    # Strip strings
    df = strip_strings(df)

    n1 = df.isnull().sum().sum()
    show("AI_Health_2026.csv", r0, len(df), n0, n1)
    print(f"\n  Health_Risk distribution after cleaning:")
    for risk, cnt in df["Health_Risk"].value_counts().items():
        bar = "█" * (cnt // 10)
        print(f"    {risk:8s}: {cnt:4d}  {bar}")

    save(df, "ai_health_clean.csv")
    return df


# ─── 3. Weather-related disease prediction.csv ────────────

def clean_weather():
    section("CLEANING 3/6  —  Weather-related disease prediction.csv")

    df  = pd.read_csv(os.path.join(RAW, "Weather-related disease prediction.csv"))
    r0, d0 = len(df), df.duplicated().sum()
    print(f"\n  Raw state: {r0} rows | {d0} duplicates")

    # Drop duplicates
    df = df.drop_duplicates()

    # Strip strings
    df = strip_strings(df)

    # Clip weather ranges
    df["Age"]               = df["Age"].clip(0, 120)
    df["Temperature (C)"]   = df["Temperature (C)"].clip(-50, 60)
    df["Humidity"]          = df["Humidity"].clip(0, 1)
    df["Wind Speed (km/h)"] = df["Wind Speed (km/h)"].clip(0, 300)

    r1, d1 = len(df), df.duplicated().sum()
    show("Weather-related disease prediction.csv", r0, r1,
         before_dups=d0, after_dups=d1)

    print(f"\n  Disease distribution after cleaning (top 10):")
    for d, c in df["prognosis"].value_counts().head(10).items():
        print(f"    {d:40s}: {c}")

    save(df, "weather_clean.csv")
    return df


# ─── 4. symptom_precaution.csv ────────────────────────────

def clean_symptom_precaution():
    section("CLEANING 4/6  —  symptom_precaution.csv")

    df  = pd.read_csv(os.path.join(RAW, "symptom_precaution.csv"))
    r0, n0 = len(df), df.isnull().sum().sum()
    print(f"\n  Raw state: {r0} rows | {n0} nulls")

    # Strip all strings
    df = strip_strings(df)

    # Fix disease name trailing spaces
    df["Disease"] = df["Disease"].str.strip().replace({
        "Diabetes ":     "Diabetes",
        "Hypertension ": "Hypertension"
    })

    # Fill NaN precautions with fallback
    for col in ["Precaution_1","Precaution_2","Precaution_3","Precaution_4"]:
        cnt = df[col].isnull().sum()
        if cnt > 0:
            df[col] = df[col].fillna("Consult a qualified doctor")
            print(f"  🧹  {col}: {cnt} NaN → filled with fallback")

    n1 = df.isnull().sum().sum()
    show("symptom_precaution.csv", r0, len(df), n0, n1)

    save(df, "symptom_precaution_clean.csv")
    return df


# ─── 5. Symptom2Disease.csv ───────────────────────────────

def clean_symptom2disease():
    section("CLEANING 5/6  —  Symptom2Disease.csv")

    df  = pd.read_csv(os.path.join(RAW, "Symptom2Disease.csv"))
    r0, n0, d0 = len(df), df.isnull().sum().sum(), df.duplicated().sum()
    print(f"\n  Raw state: {r0} rows | {n0} nulls | {d0} duplicates")

    # Drop unnamed index column
    unnamed = [c for c in df.columns if "unnamed" in c.lower()]
    if unnamed:
        df = df.drop(columns=unnamed)
        print(f"  🧹  Dropped unnamed columns: {unnamed}")

    # Strip text and label
    df["text"]  = df["text"].str.strip()
    df["label"] = df["label"].str.strip()

    # Drop real text duplicates (same label + same text)
    df = df.drop_duplicates(subset=["label","text"])

    # Remove rows with too-short text (<5 chars)
    short = (df["text"].str.len() < 5).sum()
    if short > 0:
        df = df[df["text"].str.len() >= 5]
        print(f"  🧹  Removed {short} too-short text rows")

    r1, d1 = len(df), df.duplicated(subset=["label","text"]).sum()
    show("Symptom2Disease.csv", r0, r1, n0, df.isnull().sum().sum(),
         d0, d1)

    print(f"\n  Label distribution after cleaning:")
    for label, cnt in df["label"].value_counts().items():
        print(f"    {label:35s}: {cnt}")

    save(df, "symptom2disease_clean.csv")
    return df


# ─── 6. All recommendation files ─────────────────────────

def clean_recommendation_files():
    section("CLEANING 6/6  —  Recommendation Files")

    files = {
        "symptom_Description.csv":  "symptom_description_clean.csv",
        "description.csv":          "description_clean.csv",
        "medications.csv":          "medications_clean.csv",
        "diets.csv":                "diets_clean.csv",
        "precautions.csv":          "precautions_clean.csv",
        "workout.csv":              "workout_clean.csv",
        "Symptom-severity.csv":     "symptom_severity_clean.csv",
    }

    print()
    for raw_name, clean_name in files.items():
        path = os.path.join(RAW, raw_name)
        if not os.path.exists(path):
            print(f"  ⚠️   Not found (skip): {raw_name}")
            continue
        df = pd.read_csv(path)
        df = strip_strings(df)
        if "Disease" in df.columns:
            df["Disease"] = df["Disease"].str.strip().replace({
                "Diabetes ":     "Diabetes",
                "Hypertension ": "Hypertension"
            })
        n = df.isnull().sum().sum()
        d = df.duplicated().sum()
        status = "✅" if n == 0 and d == 0 else "⚠️"
        print(f"  {status}  {raw_name:40s}  rows={len(df):4d}  nulls={n}  dups={d}")
        save(df, clean_name)


# ─── Final Validation ─────────────────────────────────────

def validate():
    section("FINAL VALIDATION")

    files = sorted(os.listdir(CLEAN_DIR))
    print(f"\n  {len(files)} cleaned files found in data/processed/cleaned/\n")

    # Structural null columns (expected sparse format — NOT data errors)
    STRUCTURAL_NULL_COLS = {f"Symptom_{i}" for i in range(4, 18)}

    print(f"  {'FILE':<40}  {'ROWS':>6}  {'NULLS':>6}  {'DUPS':>5}  STATUS")
    print(f"  {'─'*40}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*10}")

    all_ok = True
    for fname in files:
        if not fname.endswith(".csv"):
            continue
        df    = pd.read_csv(os.path.join(CLEAN_DIR, fname))
        # Only count non-structural nulls
        non_struct_nulls = df.drop(
            columns=[c for c in df.columns if c in STRUCTURAL_NULL_COLS],
            errors="ignore"
        ).isnull().sum().sum()
        dups  = df.duplicated().sum()
        ok    = non_struct_nulls == 0 and dups == 0
        if not ok: all_ok = False
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {fname:<40}  {len(df):>6}  {non_struct_nulls:>6}  {dups:>5}  {status}")

    print(f"\n  {'─'*60}")
    if all_ok:
        print("  ✅  ALL FILES CLEAN — Ready for preprocessing!")
        print(f"\n  ▶   Next: python notebooks/03_preprocessing.py")
    else:
        print("  ❌  Some files still have issues — check above")


# ─── MAIN ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "█"*60)
    print("  COMPREHENSIVE HEALTH AI — DATA CLEANING")
    print("  Fixing all issues found in quality audit")
    print("█"*60)

    clean_dataset()
    clean_ai_health()
    clean_weather()
    clean_symptom_precaution()
    clean_symptom2disease()
    clean_recommendation_files()
    validate()

    print("\n" + "█"*60)
    print("  ✅  DATA CLEANING COMPLETE")
    print(f"  📁  Cleaned files saved → data/processed/cleaned/")
    print("█"*60)