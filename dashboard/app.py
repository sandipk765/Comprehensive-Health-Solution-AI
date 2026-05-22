"""
Comprehensive Health Solution AI - Main Dashboard
==================================================
Entry point for the complete health prediction system.

Command: streamlit run dashboard/app.py
"""

import os, sys, pickle, warnings, importlib.util

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import streamlit as st

st.set_page_config(
    page_title="Comprehensive Health AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Force-load project config.py (avoids system-level 'config' package conflict) ──
_config_path = os.path.join(BASE, "config.py")
_spec = importlib.util.spec_from_file_location("config", _config_path)
config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config)
sys.modules["config"] = config

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import re

# ── Import translation helper ─────────────────────────────────
_dashboard_dir = os.path.dirname(os.path.abspath(__file__))
_trans_path = os.path.join(_dashboard_dir, "translations.py")
if os.path.exists(_trans_path):
    _t_spec = importlib.util.spec_from_file_location("translations", _trans_path)
    _t_mod = importlib.util.module_from_spec(_t_spec)
    _t_spec.loader.exec_module(_t_mod)
    T = _t_mod.T
else:

    def T(key: str, lang: str = "en") -> str:
        return key


# ── CSS ───────────────────────────────────────────────────────
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    st.markdown(
        """<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Space+Mono&family=Inter:wght@300;400;500&display=swap');
    .stApp{background:#070710!important;color:#E8E8F0}
    [data-testid="stSidebar"]{background:#09090F!important;border-right:1px solid rgba(0,255,178,.12)}
    .stButton button{border:1px solid #00FFB2!important;background:transparent!important;
        color:#00FFB2!important;font-family:'Space Mono',monospace!important;border-radius:8px!important}
    .stButton button:hover{background:#00FFB2!important;color:#070710!important}
    [data-testid="metric-container"]{background:#0E0E1A!important;border:1px solid rgba(0,255,178,.15)!important;
        border-radius:14px!important;padding:16px!important}
    </style>""",
        unsafe_allow_html=True,
    )

# ── Session state ─────────────────────────────────────────────
for k, v in [
    ("page", "🏠  Home"),
    ("last_disease", ""),
    ("last_confidence", 0.0),
    ("fetched_weather", {}),
    ("lang", "en"),
    ("nlp_text_input", ""),
    ("delete_pending_id", None),
    ("delete_all_pending", False),
]:
    if k not in st.session_state:
        st.session_state[k] = v


# ── Loaders ───────────────────────────────────────────────────
@st.cache_resource
def load_e1():
    try:
        with open(config.E1_MODEL, "rb") as f:
            model = pickle.load(f)
        with open(config.E1_META, "rb") as f:
            meta = pickle.load(f)
        return model, meta
    except:
        return None, None


@st.cache_resource
def load_e2():
    try:
        with open(config.E2_MODEL, "rb") as f:
            model = pickle.load(f)
        with open(config.E2_META, "rb") as f:
            meta = pickle.load(f)
        return model, meta
    except:
        return None, None


@st.cache_resource
def load_e3():
    try:
        with open(config.E3_MODEL, "rb") as f:
            model = pickle.load(f)
        with open(config.E3_META, "rb") as f:
            meta = pickle.load(f)
        return model, meta
    except:
        return None, None


@st.cache_resource
def load_e4():
    try:
        with open(config.E4_MODEL, "rb") as f:
            model = pickle.load(f)
        with open(config.E4_META, "rb") as f:
            meta = pickle.load(f)
        return model, meta
    except:
        return None, None


@st.cache_resource
def load_rec():
    try:
        from src.recommendation.recommender import RecommendationEngine
        return RecommendationEngine()
    except:
        return None


def not_trained(engine, lang="en"):
    st.error(
        T("Error", lang)
        + f": {engine} "
        + ("model not trained yet.\nRun: python train_all_models.py")
    )


# ── Sidebar ───────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown(
            """
        <div style='padding:18px 0 24px'>
          <div style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;color:#E8E8F0'>
            🧠 Health<br><span style='color:#00FFB2'>Solution AI</span>
          </div>
          <div style='font-family:Space Mono,monospace;font-size:.55rem;
                      color:#00FFB2;letter-spacing:.15em;margin-top:6px'>
            COMPREHENSIVE · AI · v1.0
          </div>
        </div>""",
            unsafe_allow_html=True,
        )

        # ── Language is fixed to English — selector removed ──
        lang = "en"
        st.session_state.lang = lang

        st.markdown("---")

        pages = [
            ("🏠  Home",                 "Overview of all 6 agents"),
            ("🔍  Symptom Checker",      "Engine 1 · Random Forest · 41 diseases"),
            ("❤️  Health Risk",          "Engine 2 · XGBoost · 3 risk levels"),
            ("🌤  Climate Disease",      "Engine 3 · LightGBM · 11 diseases"),
            ("💬  Health Text Analyzer", "Engine 4 · TF-IDF+SVM · 24 diseases"),
            ("💊  Recommendations",      "Allopathic + Ayurvedic + Diet"),
            ("📄  Report",               "PDF Report + Patient Records"),
        ]

        st.markdown(
            "<div style='font-family:Space Mono,monospace;font-size:.55rem;"
            "color:#3A3A5A;text-transform:uppercase;letter-spacing:.1em;"
            "margin-bottom:8px'>Navigation</div>",
            unsafe_allow_html=True,
        )

        for page_key, hint in pages:
            key = page_key.split("  ")[1] if "  " in page_key else page_key
            # REMOVED: width="stretch"
            if st.button(page_key, key=f"nav_{key}", help=hint):
                st.session_state.page = page_key
                st.rerun()

        st.markdown("---")
        st.markdown(
            """
        <div style='font-family:Space Mono,monospace;font-size:.5rem;color:#2A2A3A;
                    text-align:center;padding:8px 0'>
          ⚠️ For educational use only. Always consult a qualified doctor.
        </div>""",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════
def page_home(lang="en"):
    st.markdown(
        f"""
    <div style='padding:50px 0 30px'>
      <div style='font-family:Space Mono,monospace;font-size:.7rem;color:#00FFB2;
                  letter-spacing:.2em;text-transform:uppercase;margin-bottom:14px'>
        ◈ AI-POWERED HEALTH INTELLIGENCE
      </div>
      <div style='font-family:Syne,sans-serif;font-size:3.8rem;font-weight:800;
                  line-height:1.05;color:#E8E8F0'>
        COMPREHENSIVE<br><span style='color:#00FFB2'>HEALTH</span> AI
      </div>
      <div style='font-family:Inter,sans-serif;font-size:1rem;color:#7070A0;
                  max-width:560px;margin-top:16px;line-height:1.8'>
        Five intelligent agents. One unified health platform. Predict diseases, assess risk, and get Allopathic + Ayurvedic recommendations — all powered by machine learning.
      </div>
    </div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (v, lbl) in zip(
        [c1, c2, c3, c4, c5],
        [
            ("2,88,282+", "Training Records"),
            ("100+",      "Diseases"),
            ("133",       "Symptoms"),
            ("5",         "AI Agents"),
            ("2",         "Medicine Systems"),
        ],
    ):
        with col:
            st.metric(lbl, v)

    st.markdown("---")

    agents = [
        ("🔍", "Symptom Agent",   "#00FFB2", "Extracts symptoms from dropdown or free text. Computes severity score."),
        ("🧠", "Diagnosis Agent", "#7B61FF", "Random Forest + XGBoost predict disease and health risk level."),
        ("🌤", "Climate Agent",   "#FFB800", "LightGBM predicts disease from weather + symptom context."),
        ("🥗", "Nutrition Agent", "#00FFB2", "Diet, workout, Ayurvedic yoga plans — personalised per disease."),
        ("🚨", "Emergency Agent", "#FF3B6B", "Detects critical vitals and disease alerts. Provides 112 guidance."),
    ]

    st.markdown(
        "<div style='font-family:Syne,sans-serif;font-size:1.5rem;font-weight:700;"
        "color:#E8E8F0;margin-bottom:20px'>The <span style='color:#00FFB2'>5 AI Agents"
        "</span></div>",
        unsafe_allow_html=True,
    )
    for i in range(0, 5, 2):
        ca, cb = st.columns(2)
        for j, col in enumerate([ca, cb]):
            if i + j < 5:
                ico, nm, c, desc = agents[i + j]
                with col:
                    st.markdown(
                        f"""<div style='background:#0E0E1A;border:1px solid {c}18;
                    border-radius:18px;padding:22px;margin-bottom:14px'>
                    <div style='font-size:1.6rem;margin-bottom:8px'>{ico}</div>
                    <div style='font-family:Syne,sans-serif;font-size:1.05rem;font-weight:700;
                                color:#E8E8F0;margin-bottom:8px'>{nm}</div>
                    <div style='font-family:Inter,sans-serif;font-size:.84rem;color:#7070A0;
                                line-height:1.6'>{desc}</div></div>""",
                        unsafe_allow_html=True,
                    )


# ═══════════════════════════════════════
# PAGE 2 — SYMPTOM CHECKER
# ═══════════════════════════════════════
def page_symptom(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#00FFB2;
                letter-spacing:.15em;margin-bottom:6px'>{T("ENGINE 01 — RANDOM FOREST", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("Symptom Checker", lang)}</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Select symptoms → AI predicts disease with confidence scores", lang)}</div></div>""",
        unsafe_allow_html=True,
    )

    model, meta = load_e1()
    if model is None:
        not_trained("Engine 1", lang)
        return

    all_syms = meta["all_symptoms"]
    sev_map = meta["severity_map"]
    le = meta["label_encoder"]
    disp_syms = [s.replace("_", " ").title() for s in all_syms]

    col1, col2 = st.columns([3, 1])
    with col1:
        selected_disp = st.multiselect(
            T("Symptoms:", lang),
            disp_syms,
            placeholder=T("Type or scroll to find symptoms...", lang),
            label_visibility="collapsed",
        )
    selected_raw = [s.lower().replace(" ", "_") for s in selected_disp]

    with col2:
        st.metric(T("Available", lang), len(all_syms))
        st.metric(T("Selected", lang), len(selected_raw))
        if selected_raw:
            st.metric(
                T("Severity Score", lang), sum(sev_map.get(s, 1) for s in selected_raw)
            )

    if selected_raw:
        chunks = [selected_raw[i : i + 5] for i in range(0, len(selected_raw), 5)]
        for chunk in chunks:
            cols = st.columns(len(chunk))
            for c, s in zip(cols, chunk):
                w = sev_map.get(s, 1)
                clr = "#FF3B6B" if w >= 5 else "#FFB800" if w >= 3 else "#00FFB2"
                with c:
                    st.markdown(
                        f"""<div style='background:#0E0E1A;border:1px solid {clr}33;
                    border-radius:10px;padding:8px;text-align:center;margin:3px 0'>
                    <div style='font-size:.7rem;color:#E8E8F0'>{s.replace("_", " ").title()}</div>
                    <div style='font-family:Space Mono,monospace;color:{clr};
                                font-size:1rem;font-weight:700'>{w}</div>
                    <div style='font-size:.55rem;color:#7070A0'>{T("severity", lang)}</div>
                    </div>""",
                        unsafe_allow_html=True,
                    )

    st.markdown("---")
    # REMOVED: width="stretch"
    if st.button(T("🔍  Predict Disease", lang), type="primary"):
        if len(selected_raw) < 2:
            st.warning(T("Please select at least 2 symptoms.", lang))
            return

        vec = np.zeros(len(all_syms))
        sym2idx = {s: i for i, s in enumerate(all_syms)}
        for s in selected_raw:
            if s in sym2idx:
                vec[sym2idx[s]] = sev_map.get(s, 1)
        X = vec.reshape(1, -1)

        proba = model.predict_proba(X)[0]
        top3 = np.argsort(proba)[-3:][::-1]
        st.session_state.last_disease = le.classes_[top3[0]]
        st.session_state.last_confidence = proba[top3[0]] * 100
        st.success(T("✅ Analysis complete!", lang))

        for i, idx in enumerate(top3):
            d = le.classes_[idx]
            p = proba[idx] * 100
            clr = ["#00FFB2", "#7B61FF", "#7070A0"][i]
            st.markdown(
                f"""<div style='background:#0E0E1A;border:1px solid {clr}22;
            border-radius:12px;padding:18px;margin-bottom:10px'>
            <div style='display:flex;justify-content:space-between;align-items:center'>
            <span style='font-family:Syne,sans-serif;font-size:1.05rem;
                         font-weight:700;color:#E8E8F0'>#{i + 1}  {d}</span>
            <span style='font-family:Space Mono,monospace;color:{clr};
                         font-size:.9rem'>{p:.1f}%</span></div>
            <div style='background:#1A1A2A;border-radius:4px;height:5px;
                        margin-top:10px;overflow:hidden'>
            <div style='background:{clr};width:{int(p)}%;height:100%'></div>
            </div></div>""",
                unsafe_allow_html=True,
            )
        st.info(
            T(
                "💊 Go to **Recommendations** for medicines, diet and Ayurvedic treatment.",
                lang,
            )
        )


# ═══════════════════════════════════════
# PAGE 3 — HEALTH RISK
# ═══════════════════════════════════════
def page_health_risk(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#7B61FF;
                letter-spacing:.15em;margin-bottom:6px'>{T("ENGINE 02 — XGBOOST", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("Health Risk Predictor", lang)}</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Input vitals + lifestyle → Low / Medium / High risk classification", lang)}</div></div>""",
        unsafe_allow_html=True,
    )

    model, meta = load_e2()
    if model is None:
        not_trained("Engine 2", lang)
        return

    scaler = meta["scaler"]
    cat_enc = meta["cat_encoders"]
    t_le = meta["label_encoder"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{T('📊 Vital Signs', lang)}**")
        age = st.slider(T("Age", lang), 18, 90, 35)
        bmi = st.slider(T("BMI", lang), 15.0, 45.0, 24.0, 0.1)
        hr = st.slider(T("Heart Rate (bpm)", lang), 50, 180, 75)
        rhr = st.slider(T("Resting Heart Rate", lang), 40, 120, 68)
        bo = st.slider(T("Blood Oxygen (%)", lang), 85.0, 100.0, 98.0, 0.1)
    with c2:
        st.markdown(f"**{T('🏃 Lifestyle', lang)}**")
        steps = st.slider(T("Steps / Day", lang), 0, 25000, 7000)
        sleep = st.slider(T("Sleep Hours", lang), 3.0, 12.0, 7.5, 0.5)
        stress = st.slider(T("Stress Level (1–10)", lang), 1, 10, 5)
        calories = st.slider(T("Calories Burned", lang), 500, 5000, 2200)

        act_opts = [T("Low", lang), T("Moderate", lang), T("High", lang)]
        activity_disp = st.selectbox(T("Activity Level", lang), act_opts)
        act_en_map = {
            T("Low", lang): "Low",
            T("Moderate", lang): "Moderate",
            T("High", lang): "High",
        }
        activity = act_en_map.get(activity_disp, activity_disp)

        gen_opts = [T("Male", lang), T("Female", lang)]
        gender_disp = st.selectbox(T("Gender", lang), gen_opts)
        gen_en_map = {T("Male", lang): "Male", T("Female", lang): "Female"}
        gender = gen_en_map.get(gender_disp, gender_disp)

        yn_opts = [T("No", lang), T("Yes", lang)]
        yn_en = {T("No", lang): "No", T("Yes", lang): "Yes"}

        smoking_disp = st.selectbox(T("Smoking", lang), yn_opts)
        smoking = yn_en.get(smoking_disp, smoking_disp)

        alcohol_disp = st.selectbox(T("Alcohol", lang), yn_opts)
        alcohol = yn_en.get(alcohol_disp, alcohol_disp)

    # REMOVED: width="stretch"
    if st.button(T("⚡  Predict Health Risk", lang), type="primary"):
        act_map = {"Low": 1, "Moderate": 2, "High": 3}
        bmi_hr = bmi * hr / 100
        steps_s = steps / (sleep + 1)
        stress_a = stress * act_map[activity]

        num_vals = [
            [
                age,
                bmi,
                hr,
                rhr,
                bo,
                steps,
                sleep,
                stress,
                calories,
                bmi_hr,
                steps_s,
                stress_a,
            ]
        ]
        cat_vals = []
        for col, val in zip(config.E2_CAT_COLS, [gender, activity, smoking, alcohol]):
            enc = cat_enc[col]
            try:
                cat_vals.append(int(enc.transform([val])[0]))
            except:
                cat_vals.append(0)

        num_scaled = scaler.transform(num_vals)
        X = np.hstack([num_scaled, [cat_vals]])

        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        level = t_le.inverse_transform([pred])[0]
        st.session_state.last_disease = level
        st.session_state.last_confidence = np.max(proba) * 100

        col_map = {"Low": "#00FFB2", "Medium": "#FFB800", "High": "#FF3B6B"}
        emo_map = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
        rc = col_map.get(level, "#7070A0")
        em = emo_map.get(level, "⚪")
        level_translated = T(level, lang)

        st.markdown(
            f"""<div style='background:#0E0E1A;border:2px solid {rc}44;
        border-radius:20px;padding:36px;text-align:center;margin:20px 0;
        box-shadow:0 0 40px {rc}15'>
        <div style='font-size:2.5rem;margin-bottom:10px'>{em}</div>
        <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#7070A0;
                    letter-spacing:.15em;text-transform:uppercase'>{T("Health Risk Level", lang)}</div>
        <div style='font-family:Syne,sans-serif;font-size:3.5rem;font-weight:800;
                    color:{rc};margin:6px 0'>{level_translated.upper()}</div>
        </div>""",
            unsafe_allow_html=True,
        )

        classes_ordered = ["Low", "Medium", "High"]
        proba_dict = {}
        for cls in classes_ordered:
            try:
                idx = list(t_le.classes_).index(cls)
                proba_dict[cls] = float(proba[idx]) * 100
            except:
                proba_dict[cls] = 0.0

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=proba_dict.get("High", 0),
                title={
                    "text": T("High Risk %", lang),
                    "font": {"color": "#7070A0", "size": 12},
                },
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#7070A0"},
                    "bar": {"color": rc},
                    "bgcolor": "#0E0E1A",
                    "bordercolor": "#1A1A2A",
                    "steps": [
                        {"range": [0, 33], "color": "rgba(0,255,178,.08)"},
                        {"range": [33, 66], "color": "rgba(255,184,0,.08)"},
                        {"range": [66, 100], "color": "rgba(255,59,107,.08)"},
                    ],
                },
                number={"font": {"color": "#E8E8F0", "size": 36}, "suffix": "%"},
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=260
        )
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════
# PAGE 4 — CLIMATE DISEASE
# ═══════════════════════════════════════
def page_climate(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#FFB800;
                letter-spacing:.15em;margin-bottom:6px'>{T("ENGINE 03 — LIGHTGBM", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("Climate Disease Predictor", lang)}</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Temperature + Humidity + Symptoms → Most likely weather-related disease", lang)}
    </div></div>""",
        unsafe_allow_html=True,
    )

    model, meta = load_e3()
    if model is None:
        not_trained("Engine 3", lang)
        return

    le = meta["label_encoder"]
    scaler = meta["scaler"]
    cont_c = meta["continuous_cols"]
    bin_c = meta["binary_cols"]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"**{T('🌡️ Environment', lang)}**")
        age = st.number_input(T("Age", lang), 1, 100, 30)
        gen_opts_c = [T("Male", lang) + " (1)", T("Female", lang) + " (0)"]
        gen = st.selectbox(T("Gender", lang), gen_opts_c)
        gval = 1 if "(1)" in gen else 0
        temp = st.slider(T("Temperature °C", lang), -10.0, 50.0, 28.0, 0.5)
        hum = st.slider(T("Humidity (0–1)", lang), 0.0, 1.0, 0.65, 0.01)
        wind = st.slider(T("Wind km/h", lang), 0.0, 60.0, 12.0, 0.5)

    with c2:
        st.markdown(f"**{T('🤒 Symptoms Present', lang)}**")
        sym_vals = {}
        disp_bin = list(bin_c)
        chunks = [disp_bin[i : i + 3] for i in range(0, len(disp_bin), 3)]
        for chunk in chunks:
            cols = st.columns(len(chunk))
            for col, sym in zip(cols, chunk):
                with col:
                    sym_vals[sym] = (
                        1
                        if st.checkbox(sym.replace("_", " ").title(), key=f"cl_{sym}")
                        else 0
                    )

    # REMOVED: width="stretch"
    if st.button(T("🌍  Predict Disease", lang), type="primary"):
        heat = temp * hum
        wchill = temp - wind * 0.1
        cont_vals = []
        for c in cont_c:
            if c == "Age":
                cont_vals.append(age)
            elif c == "Temperature (C)":
                cont_vals.append(temp)
            elif c == "Humidity":
                cont_vals.append(hum)
            elif c == "Wind Speed (km/h)":
                cont_vals.append(wind)
            elif c == "HeatIndex":
                cont_vals.append(heat)
            elif c == "WindChill":
                cont_vals.append(wchill)
            else:
                cont_vals.append(0)

        cont_scaled = scaler.transform([cont_vals])
        bin_vals = [sym_vals.get(b, 0) for b in bin_c]
        X = np.hstack([cont_scaled, [[gval] + bin_vals]])

        pred = model.predict(X)[0]
        disease = le.inverse_transform([pred])[0]
        st.session_state.last_disease = disease
        try:
            proba = model.predict_proba(X)[0]
            conf = proba[pred] * 100
        except:
            conf = 80.0
        st.session_state.last_confidence = conf

        st.markdown(
            f"""<div style='background:#0E0E1A;border:2px solid rgba(255,184,0,.35);
        border-radius:20px;padding:36px;margin:20px 0'>
        <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#7070A0;
                    letter-spacing:.12em;text-transform:uppercase'>{T("Most Likely Disease", lang)}</div>
        <div style='font-family:Syne,sans-serif;font-size:2.4rem;font-weight:800;
                    color:#FFB800;margin-top:12px'>{disease}</div>
        <div style='margin-top:16px;font-family:Space Mono,monospace;font-size:.65rem;
                    color:#7070A0'>{temp}°C · {int(hum * 100)}% humidity · {wind} km/h wind</div>
        </div>""",
            unsafe_allow_html=True,
        )
        st.info(T("💡 Go to **Recommendations** for treatment details.", lang))


# ═══════════════════════════════════════
# PAGE 5 — Health Text Analyzer
# ═══════════════════════════════════════
def page_nlp_nutrition(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#7B61FF;
                letter-spacing:.15em;margin-bottom:6px'>{T("ENGINE 04 — TF-IDF + SVM", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("NLP Text Engine", lang)}</div>
    <div style='font-family:Space Mono,monospace;font-size:.7rem;color:#00FFB2;margin-top:2px'>Health Text Analyzer</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Describe symptoms in plain English → AI predicts disease", lang)}
    </div></div>""",
        unsafe_allow_html=True,
    )

    model, meta = load_e4()
    if model is None:
        not_trained("Engine 4", lang)
        return

    le = meta["label_encoder"]
    tfidf = meta["tfidf"]

    examples = [
        (
            "🤒 High fever + muscle pain",
            "I have a high fever, severe headache, and my whole body aches. I feel very weak and have chills.",
        ),
        (
            "🫁 Persistent cough & chest tightness",
            "I've been coughing for two weeks, sometimes bringing up green mucus. My chest feels tight and I'm short of breath.",
        ),
        (
            "🧠 Severe headache & sensitivity to light",
            "I have a throbbing headache on one side of my head, nausea, and bright lights hurt my eyes. I need to lie down.",
        ),
        (
            "🦷 Stomach pain & bloating after meals",
            "After eating, I get sharp stomach pain, bloating, and sometimes diarrhea. It's been going on for months.",
        ),
        (
            "🩸 Joint swelling & morning stiffness",
            "My knees and wrists are swollen and painful, especially in the morning. The stiffness lasts over an hour.",
        ),
    ]

    st.markdown(
        f"""<div style='font-family:Space Mono,monospace;font-size:.6rem;color:#7B61FF;
    margin-bottom:8px'>{T("📋 TRY AN EXAMPLE", lang)}</div>""",
        unsafe_allow_html=True,
    )

    cols = st.columns(len(examples))
    for idx, (title, text) in enumerate(examples):
        with cols[idx]:
            # REMOVED: width="stretch"
            if st.button(title, key=f"ex_{idx}"):
                st.session_state.nlp_text_input = text
                st.rerun()

    st.markdown("---")

    c_txt, c_meta = st.columns([3, 1])
    with c_txt:
        placeholder_txt = T("Type your symptoms here...", lang)
        text = st.text_area(
            T("Describe your symptoms in plain English:", lang),
            height=130,
            label_visibility="collapsed",
            placeholder=placeholder_txt,
            key="nlp_text_input",
        )

    with c_meta:
        wc = len(text.split()) if text.strip() else 0
        st.metric(T("Words", lang), wc)
        st.metric(T("Min Recommended", lang), "5")
        if wc >= 5:
            st.success(T("✅ Ready", lang))
        elif wc > 0:
            st.warning(T("⚠️ More detail", lang))

    # REMOVED: width="stretch"
    if st.button(T("🔬  Analyse Text", lang), type="primary"):
        if wc < 5:
            st.warning(
                T("Please describe your symptoms in more detail (5+ words).", lang)
            )
            return

        def clean(t):
            t = t.lower()
            t = re.sub(r"[^a-z\s]", " ", t)
            return " ".join(w for w in t.split() if len(w) > 2)

        X = tfidf.transform([clean(text)])
        pred = model.predict(X)[0]
        disease = le.inverse_transform([pred])[0]
        st.session_state.last_disease = disease

        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)[0]
            top3i = np.argsort(scores)[-3:][::-1]
            raw = scores[top3i]
            rng = raw.max() - raw.min() + 1e-9
            pcts = (raw - raw.min()) / rng * 55 + 45
        else:
            proba = model.predict_proba(X)[0]
            top3i = np.argsort(proba)[-3:][::-1]
            pcts = proba[top3i] * 100

        st.session_state.last_confidence = pcts[0]

        st.success(T("✅ Analysis complete!", lang))
        for i, (idx, pct) in enumerate(zip(top3i, pcts)):
            d = le.classes_[idx]
            clr = ["#7B61FF", "#00FFB2", "#7070A0"][i]
            st.markdown(
                f"""<div style='background:#0E0E1A;border:1px solid {clr}22;
            border-radius:12px;padding:16px;margin-bottom:10px'>
            <div style='display:flex;justify-content:space-between;align-items:center'>
            <span style='font-family:Syne,sans-serif;font-size:1.05rem;font-weight:700;
                         color:#E8E8F0'>#{i + 1}  {d}</span>
            <span style='font-family:Space Mono,monospace;color:{clr};font-size:.9rem'>
            {pct:.0f}%</span></div>
            <div style='background:#1A1A2A;border-radius:4px;height:4px;
                        margin-top:10px;overflow:hidden'>
            <div style='background:{clr};width:{pct:.0f}%;height:100%'></div>
            </div></div>""",
                unsafe_allow_html=True,
            )
        st.info(T("💊 Go to **Recommendations** for full treatment plan.", lang))


# ═══════════════════════════════════════
# PAGE 6 — RECOMMENDATIONS
# ═══════════════════════════════════════
def page_recommendations(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#00FFB2;
                letter-spacing:.15em;margin-bottom:6px'>{T("RECOMMENDATION ENGINE", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("Medical Recommendations", lang)}</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Allopathic medicines · Ayurvedic remedies · Diet · Precautions · Workout", lang)}
    </div></div>""",
        unsafe_allow_html=True,
    )

    conf = st.session_state.get("last_confidence", 0.0)
    last_disease = st.session_state.get("last_disease", "")

    if conf > 0 and last_disease:
        st.markdown("### 📊 Prediction Confidence & Risk Assessment")

        if conf >= 70:
            risk_text = "⚠️ **High** – Immediate medical attention recommended"
            risk_color = "#FF3B6B"
        elif conf >= 40:
            risk_text = "🟡 **Medium** – Consult a doctor soon"
            risk_color = "#FFB800"
        else:
            risk_text = "🟢 **Low** – Monitor symptoms, consider lifestyle changes"
            risk_color = "#00FFB2"

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=conf,
                title={
                    "text": f"Confidence for <b>{last_disease}</b>",
                    "font": {"size": 16, "color": "#E8E8F0"},
                },
                delta={
                    "reference": 50,
                    "increasing": {"color": "#00FFB2"},
                    "decreasing": {"color": "#FF3B6B"},
                },
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#7070A0", "tickwidth": 1},
                    "bar": {"color": risk_color},
                    "bgcolor": "#0E0E1A",
                    "bordercolor": "#1A1A2A",
                    "steps": [
                        {"range": [0, 33], "color": "rgba(0,255,178,0.1)"},
                        {"range": [33, 66], "color": "rgba(255,184,0,0.1)"},
                        {"range": [66, 100], "color": "rgba(255,59,107,0.1)"},
                    ],
                    "threshold": {
                        "line": {"color": "#FFFFFF", "width": 4},
                        "thickness": 0.75,
                        "value": conf,
                    },
                },
                number={"font": {"color": "#E8E8F0", "size": 40}, "suffix": "%"},
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=250,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f"<div style='text-align:center; margin-top:-15px; margin-bottom:20px; font-family:Inter; color:{risk_color};'>{risk_text}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

    rec = load_rec()
    if rec is None:
        st.error("Recommendation engine failed to load. Check data/raw/ files.")
        return

    last = st.session_state.get("last_disease", "")
    quick = [
        "Malaria",
        "Dengue",
        "Diabetes",
        "Tuberculosis",
        "Hypertension",
        "Fungal infection",
        "Pneumonia",
        "Acne",
        "Migraine",
        "Typhoid",
    ]

    st.markdown(
        "<div style='font-family:Space Mono,monospace;font-size:.6rem;color:#7070A0;"
        "letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px'>"
        "Quick Select</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(quick))
    for i, d in enumerate(quick):
        with cols[i]:
            # REMOVED: width="stretch"
            if st.button(d, key=f"q_{d}"):
                last = d

    disease = st.text_input(
        T("Disease name:", lang),
        value=last,
        placeholder=T("e.g. Malaria, Diabetes, Psoriasis...", lang),
    )

    def card_items(items, border, icon):
        if not items:
            return
        rows = "".join(
            f"""<div style='display:flex;gap:10px;padding:10px 14px;
        border-bottom:1px solid #1A1A2A;align-items:flex-start'>
        <span style='color:{border};font-size:.9rem;margin-top:1px'>{icon}</span>
        <span style='font-family:Inter,sans-serif;font-size:.87rem;
                     color:#C8C8E0;line-height:1.5'>{str(it).strip()}</span>
        </div>"""
            for it in items
        )
        st.markdown(
            f"""<div style='background:#0E0E1A;border:1px solid {border}22;
        border-radius:14px;overflow:hidden;margin-bottom:12px'>{rows}</div>""",
            unsafe_allow_html=True,
        )

    if disease.strip():
        r = rec.get_recommendations(disease.strip())

        st.markdown(
            f"""<div style='background:#0E0E1A;border:1px solid rgba(0,255,178,.2);
        border-radius:18px;padding:24px;margin:16px 0 20px'>
        <div style='font-family:Syne,sans-serif;font-size:1.8rem;font-weight:800;
                    color:#E8E8F0;margin-bottom:10px'>{r["disease"]}</div>
        <div style='font-family:Inter,sans-serif;font-size:.9rem;line-height:1.8;
                    color:#9090B8'>{r["description"]}</div></div>""",
            unsafe_allow_html=True,
        )

        tab_labels = [
            T("💊 Allopathic", lang),
            T("🌿 Ayurvedic", lang),
            T("🥗 Diet", lang),
            T("🛡️ Precautions", lang),
            T("🏋️ Workout", lang),
        ]
        t1, t2, t3, t4, t5 = st.tabs(tab_labels)

        with t1:
            a = r["allopathic"]
            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown(f"**{T('Medicines', lang)}**")
                card_items(a["medicines"], "#7B61FF", "💊")
            with c2:
                st.markdown(
                    f"""<div style='background:#0E0E1A;border:1px solid rgba(123,97,255,.2);
                border-radius:12px;padding:16px'>
                <div style='font-family:Space Mono,monospace;font-size:.6rem;color:#7070A0;
                            margin-bottom:8px'>{T("DOSAGE", lang)}</div>
                <div style='font-size:.85rem;color:#C8C8E0;margin-bottom:12px'>{a["dosage"]}</div>
                <div style='font-family:Space Mono,monospace;font-size:.6rem;color:#7070A0;
                            margin-bottom:6px'>{T("CONSULT", lang)}</div>
                <div style='font-size:.85rem;color:#C8C8E0'>{a["doctor_type"]}</div>
                </div>""",
                    unsafe_allow_html=True,
                )
            if a.get("side_effects"):
                st.markdown(f"**{T('⚠️ Side Effects', lang)}**")
                card_items(a["side_effects"], "#FF3B6B", "⚠️")

        with t2:
            ay = r["ayurvedic"]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{T('Herbs & Plants', lang)}**")
                card_items(ay["herbs"], "#00FFB2", "🌿")
            with c2:
                st.markdown(f"**{T('Home Remedies', lang)}**")
                card_items(ay["remedies"], "#00FFB2", "🍵")
            if ay.get("yoga"):
                st.markdown(f"**{T('Yoga & Pranayama', lang)}**")
                card_items(ay["yoga"], "#FFB800", "🧘")
            if ay.get("notes"):
                st.markdown(
                    f"""<div style='background:rgba(0,255,178,.04);
                border-left:3px solid #00FFB2;border-radius:0 10px 10px 0;
                padding:14px 18px;margin-top:12px'>
                <div style='font-family:Space Mono,monospace;font-size:.6rem;
                            color:#00FFB2;margin-bottom:6px'>{T("VAIDYA NOTES", lang)}</div>
                <div style='font-family:Inter,sans-serif;font-size:.87rem;
                            color:#9090B8;line-height:1.7'>{ay["notes"]}</div>
                </div>""",
                    unsafe_allow_html=True,
                )

        with t3:
            card_items(r["diet"], "#00FFB2", "🥗")
        with t4:
            card_items(r["precautions"], "#FFB800", "🛡️")
        with t5:
            card_items(r["workout"], "#FF3B6B", "🏋️")


# ═══════════════════════════════════════
# PAGE 7 — REPORT
# ═══════════════════════════════════════
def page_report(lang="en"):
    st.markdown(
        f"""<div style='margin-bottom:24px'>
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#00FFB2;
                letter-spacing:.15em;margin-bottom:6px'>{T("PDF + DATABASE", lang)}</div>
    <div style='font-family:Syne,sans-serif;font-size:2.6rem;font-weight:800;color:#E8E8F0'>
        {T("Health Report Generator", lang)}</div>
    <div style='color:#7070A0;font-size:.88rem;margin-top:6px'>
        {T("Generate downloadable PDF reports + save patient records", lang)}
    </div></div>""",
        unsafe_allow_html=True,
    )

    # ─────────────────────────────────────────────────────────────
    # Helper: delete a single record by DB id
    # ─────────────────────────────────────────────────────────────
    def delete_record_by_id(record_id):
        try:
            import sqlite3
            db_path = getattr(config, "DATABASE_PATH", "data/health_records.db")
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM patient_records WHERE id = ?", (record_id,))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Delete failed: {e}")
            return False

    # ─────────────────────────────────────────────────────────────
    # Helper: delete ALL records
    # ─────────────────────────────────────────────────────────────
    def delete_all_records():
        try:
            import sqlite3
            db_path = getattr(config, "DATABASE_PATH", "data/health_records.db")
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM patient_records")
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Delete all failed: {e}")
            return False

    # ── Process pending deletions BEFORE rendering any widgets ──
    if st.session_state.get("delete_pending_id") is not None:
        success = delete_record_by_id(st.session_state["delete_pending_id"])
        st.session_state["delete_pending_id"] = None
        if success:
            st.success("✅ Record deleted.")
        st.rerun()

    if st.session_state.get("delete_all_pending"):
        success = delete_all_records()
        st.session_state["delete_all_pending"] = False
        if success:
            st.success("✅ All records deleted.")
        st.rerun()

    t_gen, t_history = st.tabs(
        [
            T("📄  Generate Report", lang),
            T("📋  Patient History", lang),
        ]
    )

    # ═══════════════════════════════════════
    # TAB 1 — GENERATE REPORT
    # ═══════════════════════════════════════
    with t_gen:
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input(
                T("Patient Name *", lang), placeholder=T("Full name", lang)
            )
            age_p = st.number_input(T("Age", lang), 1, 120, 30)
            gen_opts_r = [T("Male", lang), T("Female", lang), T("Other", lang)]
            gender_p = st.selectbox(T("Gender", lang), gen_opts_r)
        with c2:
            # ── PDF language selector — UNCHANGED (English + Marathi kept) ──
            pdf_lang_opts = [T("English", lang), T("Marathi", lang)]
            pdf_lang_disp = st.selectbox(T("Language", lang), pdf_lang_opts)
            pdf_lang_code = "mr" if pdf_lang_disp in ["Marathi", "मराठी"] else "en"

            risk_opts = [
                T("Low", lang),
                T("Medium", lang),
                T("High", lang),
                T("Unknown", lang),
            ]
            risk_p = st.selectbox(T("Risk Level", lang), risk_opts)
            risk_en_map = {
                T("Low", lang): "Low",
                T("Medium", lang): "Medium",
                T("High", lang): "High",
                T("Unknown", lang): "Unknown",
            }
            risk_p_en = risk_en_map.get(risk_p, risk_p)

            note = st.text_area(T("Doctor's Note (optional)", lang), height=80)

        predicted = st.session_state.get("last_disease", "")
        if not predicted:
            st.warning(
                T(
                    "No prediction found. Please run a prediction first (Symptom Checker, Health Risk, Climate, or NLP).",
                    lang,
                )
            )
        conf = st.session_state.get("last_confidence", 0.0)
        sym_list = []

        # REMOVED: width="stretch"
        if st.button(T("📄  Generate PDF Report", lang), type="primary"):
            if not name.strip():
                st.error(T("Enter patient name.", lang))
                return
            if not predicted.strip():
                st.error(
                    T(
                        "No predicted disease found. Please run a prediction first.",
                        lang,
                    )
                )
                return
            if conf == 0.0:
                st.warning(T("Confidence not available. Using 80% as fallback.", lang))
                conf = 80.0

            try:
                from src.utils.report_generator import generate_health_report
                import datetime

                rec_engine = load_rec()
                rec_data = None
                if rec_engine is not None:
                    rec_data = rec_engine.get_recommendations(predicted.strip())

                report = {
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "symptom_analysis": {
                        "symptoms": sym_list,
                        "symptom_count": len(sym_list),
                        "total_severity": len(sym_list) * 2,
                    },
                    "disease_prediction": {
                        "top_prediction": predicted,
                        "confidence": conf,
                        "top3": [{"disease": predicted, "confidence": conf}],
                    },
                    "emergency": {
                        "is_emergency": risk_p_en == "High",
                        "alerts": [],
                        "emergency_contact": "112",
                    },
                    "nutrition_plan": {"diet": [], "workout": []},
                    "final_diagnosis": predicted,
                    "confidence": conf,
                    "doctor_note": note,
                }

                if rec_data:
                    report["allopathic"] = rec_data.get("allopathic", {})
                    allopathic = rec_data.get("allopathic", {})
                    if allopathic.get("side_effects"):
                        report["allopathic_side_effects"] = allopathic["side_effects"]
                    report["ayurvedic"] = rec_data.get("ayurvedic", {})
                    report["diet"] = rec_data.get("diet", [])
                    report["recommendations"] = {
                        "allopathic": allopathic,
                        "ayurvedic": rec_data.get("ayurvedic", {}),
                        "diet": rec_data.get("diet", []),
                    }
                    if rec_data.get("diet"):
                        report["nutrition_plan"]["diet"] = rec_data["diet"]
                    if rec_data.get("workout"):
                        report["nutrition_plan"]["workout"] = rec_data["workout"]
                else:
                    report["allopathic"] = {}
                    report["ayurvedic"] = {}
                    report["diet"] = []
                    report["recommendations"] = {}

                reports_dir = config.REPORTS_DIR
                os.makedirs(reports_dir, exist_ok=True)

                pdf_path = generate_health_report(
                    name, report, risk_p_en, reports_dir, pdf_lang_code
                )

                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                st.success(T("✅ PDF Report Generated!", lang))
                st.download_button(
                    T("⬇️  Download PDF", lang),
                    data=pdf_bytes,
                    file_name=os.path.basename(pdf_path),
                    mime="application/pdf",
                    use_container_width=True,
                )

                try:
                    from database.db_manager import save_record
                    save_record(name, report, risk_p_en)
                except:
                    pass

            except ImportError:
                st.error(T("Install fpdf2:  pip install fpdf2", lang))
            except Exception as e:
                st.error(f"{T('Error', lang)}: {e}")

    # ═══════════════════════════════════════
    # TAB 2 — PATIENT HISTORY
    # ═══════════════════════════════════════
    with t_history:

        # ── Top bar: search + delete all ──────────────────────
        top_left, top_right = st.columns([5, 1])
        with top_left:
            search = st.text_input(T("🔍 Search by patient name", lang), "")
        with top_right:
            st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
            # REMOVED: width="stretch"
            if st.button(
                "🗑️ Delete All",
                type="secondary",
                key="delete_all_btn",
            ):
                st.session_state["delete_all_pending"] = True
                st.rerun()

        st.markdown("---")

        try:
            from database.db_manager import get_patient_history, get_all_records

            rows = get_patient_history(search.strip()) if search.strip() else get_all_records(20)

            if not rows:
                st.info(T("No records found.", lang))
            else:
                for row in rows:
                    record_id = row[0]
                    nm  = row[1]
                    dt  = row[2]
                    dis = row[4] or "—"
                    cn  = float(row[5]) if row[5] is not None else 0.0
                    rk  = row[6] or "—"
                    em  = row[8]
                    clr = "#FF3B6B" if em else "#00FFB2"

                    col_card, col_del = st.columns([9, 1])
                    with col_card:
                        st.markdown(
                            f"""<div style='background:#0E0E1A;border:1px solid #1A1A2A;
                            border-radius:12px;padding:16px;margin-bottom:8px'>
                            <div style='display:flex;justify-content:space-between;
                                        align-items:center;margin-bottom:8px'>
                              <span style='font-family:Syne,sans-serif;font-size:1rem;
                                           font-weight:700;color:#E8E8F0'>{nm}</span>
                              <span style='font-family:Space Mono,monospace;font-size:.6rem;
                                           color:#7070A0'>{dt}</span>
                            </div>
                            <div style='font-family:Inter,sans-serif;font-size:.84rem;color:#9090B8'>
                              Disease: <b style='color:#C0C0D8'>{dis}</b> ·
                              Confidence: <b style='color:#C0C0D8'>{cn:.1f}%</b> ·
                              Risk: <b style='color:{clr}'>{rk}</b>
                            </div></div>""",
                            unsafe_allow_html=True,
                        )
                    with col_del:
                        st.markdown(
                            "<div style='margin-top:16px'></div>",
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "❌",
                            key=f"del_{record_id}",
                            help=T("Delete this record", lang),
                        ):
                            st.session_state["delete_pending_id"] = record_id
                            st.rerun()

        except Exception as e:
            st.info(f"{T('Database not available', lang)}: {e}")


# ═══════════════════════════════════════
# MAIN ROUTER
# ═══════════════════════════════════════
def main():
    sidebar()
    lang = st.session_state.get("lang", "en")
    p = st.session_state.page

    if p == "🏠  Home":
        page_home(lang)
    elif p == "🔍  Symptom Checker":
        page_symptom(lang)
    elif p == "❤️  Health Risk":
        page_health_risk(lang)
    elif p == "🌤  Climate Disease":
        page_climate(lang)
    elif p == "💬  Health Text Analyzer":
        page_nlp_nutrition(lang)
    elif p == "💊  Recommendations":
        page_recommendations(lang)
    elif p == "📄  Report":
        page_report(lang)


if __name__ == "__main__":
    main()