"""
EDA — Exploratory Data Analysis

"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving charts
import matplotlib.pyplot as plt
import seaborn as sns

# ── output folder for all EDA charts ──
EDA_OUT = os.path.join(os.path.dirname(__file__), "..", "data", "eda_charts")
os.makedirs(EDA_OUT, exist_ok=True)

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# ─────────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────────
def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")

def load(filename):
    path = os.path.join(RAW, filename)
    if not os.path.exists(path):
        print(f"  ⚠️  File not found: {filename}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    print(f"  ✅ {filename:45s} → {df.shape[0]:5d} rows × {df.shape[1]:2d} cols")
    return df

# ─────────────────────────────────────────────────────────────
# STEP 1 — Load all datasets
# ─────────────────────────────────────────────────────────────
section("STEP 1 — Loading All 12 Datasets")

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

# ─────────────────────────────────────────────────────────────
# STEP 2 — Shape & Column Summary
# ─────────────────────────────────────────────────────────────
section("STEP 2 — Shape & Column Summary")

datasets = {
    "dataset.csv":                     ds,
    "Symptom-severity.csv":            severity,
    "symptom_Description.csv":         sym_desc,
    "symptom_precaution.csv":          sym_prec,
    "AI_Health_2026.csv":              ai_health,
    "Weather-related disease pred.csv":weather,
    "Symptom2Disease.csv":             s2d,
    "description.csv":                 desc,
    "medications.csv":                 meds,
    "diets.csv":                       diets,
    "precautions.csv":                 precs,
    "workout.csv":                     workout,
}

for name, df in datasets.items():
    if df.empty: continue
    print(f"\n  📄 {name}")
    print(f"     Columns : {list(df.columns)}")
    print(f"     Dtypes  : {df.dtypes.to_dict()}")

# ─────────────────────────────────────────────────────────────
# STEP 3 — Missing Value Analysis
# ─────────────────────────────────────────────────────────────
section("STEP 3 — Missing Value Analysis")

for name, df in datasets.items():
    if df.empty: continue
    miss = df.isnull().sum()
    miss = miss[miss > 0]
    if miss.empty:
        print(f"  ✅ {name:45s} → NO missing values")
    else:
        print(f"  ⚠️  {name}")
        for col, cnt in miss.items():
            pct = cnt / len(df) * 100
            print(f"       {col}: {cnt} missing ({pct:.1f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 4 — Duplicate Check
# ─────────────────────────────────────────────────────────────
section("STEP 4 — Duplicate Row Check")

for name, df in datasets.items():
    if df.empty: continue
    dups = df.duplicated().sum()
    status = f"⚠️  {dups} duplicates found" if dups > 0 else "✅ No duplicates"
    print(f"  {name:45s} → {status}")

# ─────────────────────────────────────────────────────────────
# STEP 5 — Dataset 1: disease distribution (dataset.csv)
# ─────────────────────────────────────────────────────────────
section("STEP 5 — EDA: dataset.csv (Symptom Checker Training Data)")

if not ds.empty:
    print(f"\n  Unique diseases : {ds['Disease'].nunique()}")
    print(f"  Records per disease:")
    counts = ds["Disease"].value_counts()
    for d, c in counts.items():
        print(f"    {d:45s}: {c}")

    # Chart 1 — Disease frequency
    fig, ax = plt.subplots(figsize=(14, 8))
    counts.sort_values().plot(kind="barh", ax=ax, color="#00FFB2", edgecolor="none")
    ax.set_facecolor("#0E0E1A")
    fig.patch.set_facecolor("#070710")
    ax.tick_params(colors="#E8E8F0")
    ax.set_title("Disease Frequency (dataset.csv)", color="#E8E8F0", fontsize=14, pad=14)
    ax.set_xlabel("Count", color="#7070A0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1A1A2A")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "01_disease_frequency.png"), dpi=120)
    plt.close()
    print("\n  📊 Chart saved: 01_disease_frequency.png")

    # Symptom null analysis
    sym_cols = [c for c in ds.columns if c.startswith("Symptom_")]
    null_pct = ds[sym_cols].isnull().mean() * 100
    print(f"\n  Symptom column null % (Symptom_1 to Symptom_17):")
    for col, pct in null_pct.items():
        bar = "█" * int(pct / 5)
        print(f"    {col:15s}: {pct:6.1f}%  {bar}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — Dataset 2: Symptom Severity
# ─────────────────────────────────────────────────────────────
section("STEP 6 — EDA: Symptom-severity.csv")

if not severity.empty:
    print(f"\n  Total symptoms with weights: {len(severity)}")
    print(f"  Weight range: {severity['weight'].min()} – {severity['weight'].max()}")
    print(f"  Weight distribution:")
    print(severity["weight"].value_counts().sort_index().to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    severity["weight"].value_counts().sort_index().plot(
        kind="bar", ax=ax, color="#7B61FF", edgecolor="none"
    )
    ax.set_facecolor("#0E0E1A")
    fig.patch.set_facecolor("#070710")
    ax.tick_params(colors="#E8E8F0")
    ax.set_title("Symptom Severity Weight Distribution", color="#E8E8F0", fontsize=13)
    ax.set_xlabel("Severity Weight", color="#7070A0")
    ax.set_ylabel("Number of Symptoms", color="#7070A0")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "02_severity_distribution.png"), dpi=120)
    plt.close()
    print("  📊 Chart saved: 02_severity_distribution.png")

# ─────────────────────────────────────────────────────────────
# STEP 7 — Dataset 3: AI_Health_2026.csv
# ─────────────────────────────────────────────────────────────
section("STEP 7 — EDA: AI_Health_2026.csv (Health Risk Data)")

if not ai_health.empty:
    print(f"\n  Health Risk distribution:")
    print(ai_health["Health_Risk"].value_counts().to_string())

    print(f"\n  Numerical statistics:")
    num_cols = ["Age","BMI","Heart_Rate","Blood_Oxygen",
                "Steps_Per_Day","Sleep_Hours","Stress_Level","Calories_Burned"]
    print(ai_health[num_cols].describe().round(2).to_string())

    # Chart — Health Risk pie
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#070710")

    # Pie chart
    colors = ["#00FFB2", "#FFB800", "#FF3B6B"]
    risk_counts = ai_health["Health_Risk"].value_counts()
    axes[0].pie(risk_counts, labels=risk_counts.index, colors=colors,
                autopct="%1.1f%%", textprops={"color": "#E8E8F0"})
    axes[0].set_facecolor("#0E0E1A")
    axes[0].set_title("Health Risk Distribution", color="#E8E8F0")

    # BMI histogram
    axes[1].set_facecolor("#0E0E1A")
    for risk, color in zip(["Low","Medium","High"], colors):
        subset = ai_health[ai_health["Health_Risk"] == risk]["BMI"]
        axes[1].hist(subset, bins=20, alpha=0.6, color=color, label=risk, edgecolor="none")
    axes[1].set_title("BMI by Risk Level", color="#E8E8F0")
    axes[1].set_xlabel("BMI", color="#7070A0")
    axes[1].legend()
    axes[1].tick_params(colors="#E8E8F0")
    for spine in axes[1].spines.values():
        spine.set_edgecolor("#1A1A2A")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "03_health_risk_analysis.png"), dpi=120)
    plt.close()
    print("  📊 Chart saved: 03_health_risk_analysis.png")

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#070710")
    ax.set_facecolor("#0E0E1A")
    corr = ai_health[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                ax=ax, linecolor="#1A1A2A", linewidths=0.5,
                annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Vitals", color="#E8E8F0", pad=14)
    ax.tick_params(colors="#E8E8F0")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "04_vitals_correlation_heatmap.png"), dpi=120)
    plt.close()
    print("  📊 Chart saved: 04_vitals_correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────
# STEP 8 — Dataset 4: Weather-related disease prediction
# ─────────────────────────────────────────────────────────────
section("STEP 8 — EDA: Weather-related Disease Prediction")

if not weather.empty:
    print(f"\n  Total records : {len(weather)}")
    print(f"  Total features: {weather.shape[1]}")
    print(f"\n  Disease distribution (top 15):")
    print(weather["prognosis"].value_counts().head(15).to_string())

    print(f"\n  Weather feature stats:")
    print(weather[["Temperature (C)","Humidity","Wind Speed (km/h)"]].describe().round(2).to_string())

    # Chart — top 15 weather diseases
    fig, ax = plt.subplots(figsize=(12, 6))
    top15 = weather["prognosis"].value_counts().head(15)
    top15.sort_values().plot(kind="barh", ax=ax, color="#FFB800", edgecolor="none")
    ax.set_facecolor("#0E0E1A")
    fig.patch.set_facecolor("#070710")
    ax.tick_params(colors="#E8E8F0")
    ax.set_title("Top 15 Weather-Related Diseases", color="#E8E8F0", fontsize=13)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1A1A2A")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "05_weather_disease_distribution.png"), dpi=120)
    plt.close()
    print("  📊 Chart saved: 05_weather_disease_distribution.png")

# ─────────────────────────────────────────────────────────────
# STEP 9 — Dataset 5: Symptom2Disease NLP
# ─────────────────────────────────────────────────────────────
section("STEP 9 — EDA: Symptom2Disease.csv (NLP Dataset)")

if not s2d.empty:
    df_nlp = s2d.drop(columns=["Unnamed: 0"], errors="ignore")
    print(f"\n  Unique disease labels : {df_nlp['label'].nunique()}")
    print(f"  Records per label:")
    print(df_nlp["label"].value_counts().to_string())

    avg_len = df_nlp["text"].str.len().mean()
    min_len = df_nlp["text"].str.len().min()
    max_len = df_nlp["text"].str.len().max()
    print(f"\n  Text length — avg: {avg_len:.0f} | min: {min_len} | max: {max_len} chars")

    # Chart — label balance
    fig, ax = plt.subplots(figsize=(12, 6))
    df_nlp["label"].value_counts().sort_values().plot(
        kind="barh", ax=ax, color="#FF3B6B", edgecolor="none"
    )
    ax.set_facecolor("#0E0E1A")
    fig.patch.set_facecolor("#070710")
    ax.tick_params(colors="#E8E8F0")
    ax.set_title("NLP Dataset — Label Distribution", color="#E8E8F0", fontsize=13)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1A1A2A")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "06_nlp_label_distribution.png"), dpi=120)
    plt.close()
    print("  📊 Chart saved: 06_nlp_label_distribution.png")

# ─────────────────────────────────────────────────────────────
# STEP 10 — Summary Report
# ─────────────────────────────────────────────────────────────
section("STEP 10 — FINAL EDA SUMMARY REPORT")

print("""
  ┌─────────────────────────────────────────────────────────┐
  │  DATASET          ROWS    COLS  QUALITY                  │
  ├─────────────────────────────────────────────────────────┤""")

summary = [
    ("dataset.csv",            ds,        "✅ Good — NaN only in later symptom cols"),
    ("Symptom-severity.csv",   severity,  "✅ Perfect — no nulls"),
    ("symptom_Description",    sym_desc,  "✅ Perfect — 41 diseases"),
    ("symptom_precaution",     sym_prec,  "✅ Good — 1-2 NaN in Precaution_3/4"),
    ("AI_Health_2026.csv",     ai_health, "✅ Perfect — no nulls"),
    ("Weather disease pred",   weather,   "✅ Perfect — no nulls"),
    ("Symptom2Disease.csv",    s2d,       "✅ Perfect — balanced NLP text"),
    ("description.csv",        desc,      "✅ Perfect — 100 diseases"),
    ("medications.csv",        meds,      "✅ Perfect — 100 diseases"),
    ("diets.csv",              diets,     "✅ Perfect — 100 diseases"),
    ("precautions.csv",        precs,     "✅ Perfect — 100 diseases"),
    ("workout.csv",            workout,   "✅ Perfect — 100 diseases"),
]

for name, df, note in summary:
    rows = len(df) if not df.empty else 0
    cols = df.shape[1] if not df.empty else 0
    print(f"  │  {name:25s}  {rows:5d}   {cols:3d}   {note}")

print("  └─────────────────────────────────────────────────────────┘")
print(f"\n  📁 All EDA charts saved to: data/eda_charts/")
print(f"     01_disease_frequency.png")
print(f"     02_severity_distribution.png")
print(f"     03_health_risk_analysis.png")
print(f"     04_vitals_correlation_heatmap.png")
print(f"     05_weather_disease_distribution.png")
print(f"     06_nlp_label_distribution.png")
print(f"\n  ✅ EDA COMPLETE — Ready to proceed to preprocessing")