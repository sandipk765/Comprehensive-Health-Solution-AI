"""
Helpers — Shared Utility Functions
====================================
Common utilities used across agents, models, and dashboard.
"""
import os, re, json, datetime
import pandas as pd
import numpy as np


# ── String helpers ────────────────────────────────────────────
def normalize_disease(name: str) -> str:
    """Lowercase, strip, remove special chars for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().strip())

def format_symptom(symptom: str) -> str:
    """'joint_pain' → 'Joint Pain' for display."""
    return symptom.replace("_", " ").title()

def parse_list_col(val) -> list:
    """Parse stringified Python list from CSV: \"['a','b']\" → ['a','b']"""
    import ast
    if pd.isna(val) or str(val).strip() == "": return []
    val = str(val).strip()
    if val.startswith("["):
        try: return ast.literal_eval(val)
        except: return [x.strip().strip("'\"") for x in val.strip("[]").split(",") if x.strip()]
    return [val]


# ── BMI / risk helpers ────────────────────────────────────────
def bmi_category(bmi: float) -> tuple:
    """Returns (category_str, hex_color) for a given BMI."""
    if bmi < 18.5: return ("Underweight", "#7B61FF")
    if bmi < 25.0: return ("Normal",      "#00FFB2")
    if bmi < 30.0: return ("Overweight",  "#FFB800")
    return ("Obese", "#FF3B6B")

def risk_color(level: str) -> str:
    return {"Low":"#00FFB2","Medium":"#FFB800","High":"#FF3B6B"}.get(level,"#7070A0")

def risk_emoji(level: str) -> str:
    return {"Low":"🟢","Medium":"🟡","High":"🔴"}.get(level,"⚪")


# ── Formatting ────────────────────────────────────────────────
def confidence_bar_html(value: float, color: str = "#00FFB2") -> str:
    """Return HTML string for an inline confidence bar."""
    pct = min(max(int(value), 0), 100)
    return (f"<div style='background:#1A1A2A;border-radius:4px;"
            f"height:6px;overflow:hidden'>"
            f"<div style='background:{color};width:{pct}%;height:100%'></div>"
            f"</div>")

def truncate(text: str, n: int = 120) -> str:
    return text[:n] + "..." if len(text) > n else text

def chunks(lst: list, n: int) -> list:
    """Split list into groups of n."""
    return [lst[i:i+n] for i in range(0, len(lst), n)]


# ── Time helpers ──────────────────────────────────────────────
def timestamp() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def date_str() -> str:
    return datetime.datetime.now().strftime("%B %d, %Y")


# ── File helpers ──────────────────────────────────────────────
def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump(data, f, indent=2)

def load_json(path: str) -> dict:
    with open(path) as f: return json.load(f)

def ensure_dirs(*paths):
    for p in paths: os.makedirs(p, exist_ok=True)