"""
CareFlow — Clinical Triage & Patient Acuity Decision-Support Dashboard
========================================================================
A demonstration of internal ED-style triage tooling (in the spirit of
Epic clinical decision support / Kaiser Permanente triage queues).

IMPORTANT — SCOPE OF THIS PROJECT
----------------------------------
This is a PORTFOLIO / DEMONSTRATION build only:
  * All patient data is SYNTHETICALLY GENERATED. No real patient data
    is used, stored, or transmitted anywhere.
  * The acuity model is a teaching example loosely inspired by
    published early-warning-score frameworks (MEWS / NEWS2). It is
    NOT validated, NOT clinically certified, and must never be used
    for real patient care.
  * This build runs 100% OFFLINE — no external API keys, no paid
    cloud AI services. The "clinical summary" text is produced by a
    local, deterministic, template-based natural-language generator
    that only restates the numeric risk factors already computed on
    this machine. It never infers a diagnosis or treatment plan.

Deployment target: Streamlit Community Cloud / Hugging Face Spaces
Dependencies: see requirements.txt (all open-source, no paid services)

Author: Muhammad Ibrar — AI & Full-Stack Engineering Portfolio
========================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor

# ============================================================================
# PAGE CONFIG & CLINICAL LIGHT THEME
# ============================================================================

st.set_page_config(
    page_title="CareFlow — Clinical Triage Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Calm blue/teal clinical theme, white background, high-contrast type.
CUSTOM_CSS = """
<style>
    .stApp { background-color: #FFFFFF; }
    html, body, [class*="css"] { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }

    /* Headings */
    h1, h2, h3 { color: #0B3C5D; font-weight: 700; }

    /* Persistent disclaimer banner */
    .disclaimer-banner {
        background-color: #FFF4E5;
        border-left: 6px solid #C97A00;
        color: #6B4400;
        padding: 10px 16px;
        border-radius: 6px;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 14px;
    }

    /* Urgency badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 14px;
        font-weight: 700;
        font-size: 0.80rem;
        text-align: center;
        min-width: 84px;
        letter-spacing: 0.02em;
    }
    .badge-critical { background-color: #B00020; color: #FFFFFF; }
    .badge-emergent { background-color: #E8590C; color: #FFFFFF; }
    .badge-urgent   { background-color: #E0A800; color: #3A2A00; }
    .badge-routine  { background-color: #2E9E6D; color: #FFFFFF; }

    /* Card container */
    .care-card {
        background-color: #F4F9FB;
        border: 1px solid #D7E7EC;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }

    /* Metric-like small labels */
    .small-label { color: #4A6572; font-size: 0.80rem; text-transform: uppercase; letter-spacing: 0.04em; }

    section[data-testid="stSidebar"] { background-color: #F4F9FB; border-right: 1px solid #D7E7EC; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DISCLAIMER_TEXT = (
    "⚠️ <b>Decision-support tool only. Not a diagnostic device. "
    "All clinical decisions require licensed clinician review.</b> "
    "This dashboard uses 100% synthetic data and runs fully offline."
)

CHIEF_COMPLAINTS = [
    "Chest Pain", "Respiratory Distress", "Abdominal Pain", "Trauma/Injury",
    "Neurological Symptoms", "Infection/Fever", "Allergic Reaction",
    "Psychiatric/Behavioral", "Minor Injury", "General Malaise",
]

URGENCY_TIERS = ["Routine", "Urgent", "Emergent", "Critical"]
URGENCY_COLORS = {
    "Routine": "#2E9E6D", "Urgent": "#E0A800",
    "Emergent": "#E8590C", "Critical": "#B00020",
}


# ============================================================================
# 1. SYNTHETIC DATA GENERATION
# ============================================================================

def generate_patient_data(n_patients: int = 30, shift_hours: int = 6,
                           reading_interval_min: int = 20, seed: int = None) -> pd.DataFrame:
    """
    Generate a synthetic ED patient-intake dataset covering a simulated
    shift. Each patient gets a baseline vitals profile plus a randomly
    assigned "trajectory" (stable / improving / deteriorating / volatile)
    that drives how their vitals drift across repeated readings.

    Returns a long-format DataFrame: one row per (patient, reading) with
    columns:
      patient_id, age, heart_rate, systolic_bp, diastolic_bp,
      respiratory_rate, spo2, temperature_c, pain_score,
      chief_complaint_category, minutes_since_intake, comorbidity_count
    """
    rng = np.random.default_rng(seed)
    records = []
    trajectories = ["stable", "improving", "deteriorating", "volatile"]
    # Weighted so most patients are stable/improving, a meaningful minority
    # deteriorate — mirrors a realistic ED case mix for demo purposes.
    traj_weights = [0.45, 0.20, 0.20, 0.15]

    n_readings = max(3, (shift_hours * 60) // reading_interval_min)

    for pid in range(1, n_patients + 1):
        patient_id = f"P{pid:03d}"
        age = int(np.clip(rng.normal(52, 20), 1, 99))
        comorbidity_count = int(rng.poisson(1.1))
        complaint = rng.choice(CHIEF_COMPLAINTS)
        trajectory = rng.choice(trajectories, p=traj_weights)

        # Baseline vitals — nudged by complaint category for realism.
        hr0 = rng.normal(84, 12)
        sbp0 = rng.normal(122, 15)
        dbp0 = rng.normal(78, 10)
        rr0 = rng.normal(16, 3)
        spo2_0 = rng.normal(97, 1.5)
        temp0 = rng.normal(37.0, 0.4)
        pain0 = rng.integers(0, 8)

        if complaint == "Respiratory Distress":
            rr0 += 6; spo2_0 -= 4; hr0 += 8
        elif complaint == "Chest Pain":
            hr0 += 10; sbp0 += 8; pain0 = max(pain0, 5)
        elif complaint == "Infection/Fever":
            temp0 += 1.6; hr0 += 10
        elif complaint == "Trauma/Injury":
            hr0 += 6; sbp0 -= 6; pain0 = max(pain0, 6)
        elif complaint == "Allergic Reaction":
            hr0 += 12; spo2_0 -= 2

        # Drift-per-reading depends on trajectory type.
        if trajectory == "stable":
            drift = dict(hr=0.0, sbp=0.0, rr=0.0, spo2=0.0, temp=0.0)
            noise_scale = 1.0
        elif trajectory == "improving":
            drift = dict(hr=-1.1, sbp=0.6, rr=-0.3, spo2=0.25, temp=-0.05)
            noise_scale = 0.8
        elif trajectory == "deteriorating":
            drift = dict(hr=1.6, sbp=-1.2, rr=0.55, spo2=-0.45, temp=0.08)
            noise_scale = 1.1
        else:  # volatile
            drift = dict(hr=0.0, sbp=0.0, rr=0.0, spo2=0.0, temp=0.0)
            noise_scale = 3.0

        first_intake_offset = rng.integers(0, max(1, shift_hours * 60 // 2))

        for r in range(n_readings):
            minutes_since_intake = r * reading_interval_min
            step_noise = rng.normal(0, 1, 5) * noise_scale

            hr = hr0 + drift["hr"] * r + step_noise[0] * 3
            sbp = sbp0 + drift["sbp"] * r + step_noise[1] * 4
            dbp = dbp0 + drift["sbp"] * r * 0.6 + step_noise[1] * 3
            rr = rr0 + drift["rr"] * r + step_noise[2] * 1.2
            spo2 = spo2_0 + drift["spo2"] * r + step_noise[3] * 0.6
            temp = temp0 + drift["temp"] * r + step_noise[4] * 0.15
            pain = int(np.clip(pain0 + rng.normal(0, 1.2), 0, 10))

            # Simulate occasional missing-field records (realistic EHR gaps).
            missing_roll = rng.random()
            row = {
                "patient_id": patient_id,
                "age": age,
                "heart_rate": round(float(np.clip(hr, 30, 220)), 0),
                "systolic_bp": round(float(np.clip(sbp, 60, 240)), 0),
                "diastolic_bp": round(float(np.clip(dbp, 30, 160)), 0),
                "respiratory_rate": round(float(np.clip(rr, 4, 50)), 0),
                "spo2": round(float(np.clip(spo2, 60, 100)), 0),
                "temperature_c": round(float(np.clip(temp, 33, 42)), 1),
                "pain_score": pain,
                "chief_complaint_category": complaint,
                "minutes_since_intake": int(first_intake_offset + minutes_since_intake),
                "comorbidity_count": comorbidity_count,
            }

            # ~3% chance a given vital is missing on a given reading.
            for field in ["heart_rate", "systolic_bp", "diastolic_bp",
                          "respiratory_rate", "spo2", "temperature_c"]:
                if rng.random() < 0.03:
                    row[field] = np.nan

            records.append(row)

    df = pd.DataFrame(records)
    return df


# ============================================================================
# 2. ACUITY / DETERIORATION-RISK SCORING
# ============================================================================
#
# Rule-based component: loosely modeled on early-warning-score frameworks
# (MEWS/NEWS2) — each vital sign contributes 0-3 "warning points" based on
# how far outside normal range it falls. Points are summed, weighted, and
# scaled to a 0-100 acuity score. This is a TEACHING EXAMPLE, not a
# validated clinical instrument.
#
# ML component: a scikit-learn RandomForestRegressor is trained on the
# synthetic dataset (features = vitals, label = rule-based score) purely
# to demonstrate how a model could learn/approximate the scoring logic.
# The final displayed score is a blend of both, documented below.
# ============================================================================

def _subscore_heart_rate(hr):
    if pd.isna(hr):
        return 0, "unknown"
    if hr <= 40 or hr >= 130:
        return 3, "critical range"
    if 111 <= hr < 130:
        return 2, "markedly elevated"
    if (41 <= hr <= 50) or (101 <= hr <= 110):
        return 1, "mildly abnormal"
    return 0, "normal"


def _subscore_sbp(sbp):
    if pd.isna(sbp):
        return 0, "unknown"
    if sbp <= 90 or sbp >= 220:
        return 3, "critical range"
    if 91 <= sbp <= 100:
        return 2, "low"
    if 101 <= sbp <= 110:
        return 1, "mildly low"
    return 0, "normal"


def _subscore_rr(rr):
    if pd.isna(rr):
        return 0, "unknown"
    if rr < 8 or rr >= 25:
        return 3, "critical range"
    if 21 <= rr <= 24:
        return 2, "elevated"
    if 8 <= rr <= 11:
        return 1, "mildly low"
    return 0, "normal"


def _subscore_spo2(spo2):
    if pd.isna(spo2):
        return 0, "unknown"
    if spo2 <= 91:
        return 3, "critical low"
    if 92 <= spo2 <= 93:
        return 2, "low"
    if 94 <= spo2 <= 95:
        return 1, "mildly low"
    return 0, "normal"


def _subscore_temp(t):
    if pd.isna(t):
        return 0, "unknown"
    if t < 35 or t >= 39.0:
        return 3 if t < 35 else 2, ("hypothermic" if t < 35 else "febrile")
    if 35.0 <= t < 36.0:
        return 1, "mildly low"
    if 38.0 <= t < 39.0:
        return 1, "mildly febrile"
    return 0, "normal"


def compute_acuity_score(row: pd.Series) -> dict:
    """
    Compute a 0-100 rule-based acuity/deterioration-risk score for a
    single patient reading, plus a breakdown of contributing factors.

    Returns a dict:
      {
        "score": float (0-100),
        "breakdown": {factor_name: {"points": int, "label": str, "weight": float}},
        "max_possible": float
      }
    """
    hr_pts, hr_label = _subscore_heart_rate(row.get("heart_rate"))
    sbp_pts, sbp_label = _subscore_sbp(row.get("systolic_bp"))
    rr_pts, rr_label = _subscore_rr(row.get("respiratory_rate"))
    spo2_pts, spo2_label = _subscore_spo2(row.get("spo2"))
    temp_pts, temp_label = _subscore_temp(row.get("temperature_c"))

    pain = row.get("pain_score", 0) or 0
    pain_pts = 0 if pd.isna(pain) else min(3, int(pain) // 4)  # 0-10 -> 0-3

    comorbid = row.get("comorbidity_count", 0) or 0
    comorbid_pts = min(2, int(comorbid))  # cap contribution

    age = row.get("age", 40) or 40
    age_pts = 1 if age >= 70 else 0

    # Weights reflect rough clinical priority: airway/breathing/circulation
    # signals weighted highest, consistent with early-warning-score logic.
    weights = {
        "Respiratory Rate": 1.3, "SpO2": 1.3, "Heart Rate": 1.1,
        "Systolic BP": 1.1, "Temperature": 0.8, "Pain Score": 0.6,
        "Comorbidities": 0.6, "Age (70+)": 0.6,
    }
    points = {
        "Respiratory Rate": (rr_pts, rr_label), "SpO2": (spo2_pts, spo2_label),
        "Heart Rate": (hr_pts, hr_label), "Systolic BP": (sbp_pts, sbp_label),
        "Temperature": (temp_pts, temp_label), "Pain Score": (pain_pts, f"{pain}/10"),
        "Comorbidities": (comorbid_pts, f"{comorbid} condition(s)"),
        "Age (70+)": (age_pts, f"{age} yrs"),
    }

    weighted_sum = sum(points[k][0] * weights[k] for k in points)
    max_possible = sum(3 * weights[k] if k not in ("Comorbidities", "Age (70+)")
                        else (2 if k == "Comorbidities" else 1) * weights[k]
                        for k in weights)

    score = round(100 * weighted_sum / max_possible, 1)
    score = float(np.clip(score, 0, 100))

    breakdown = {k: {"points": points[k][0], "label": points[k][1], "weight": weights[k]}
                 for k in points}

    return {"score": score, "breakdown": breakdown, "max_possible": max_possible}


def urgency_tier(score: float, thresholds: dict) -> str:
    """Map a 0-100 acuity score to an urgency tier using sidebar-adjustable cutoffs."""
    if score >= thresholds["critical"]:
        return "Critical"
    if score >= thresholds["emergent"]:
        return "Emergent"
    if score >= thresholds["urgent"]:
        return "Urgent"
    return "Routine"


@st.cache_resource(show_spinner=False)
def train_ml_model(df: pd.DataFrame):
    """
    Train a small RandomForestRegressor on the synthetic dataset to
    DEMONSTRATE a scikit-learn model learning the acuity relationship.
    Label = rule-based acuity score (computed independently per row).
    This is illustrative only — not a substitute for the documented
    rule-based logic, which remains the transparent primary score.
    """
    feature_cols = ["age", "heart_rate", "systolic_bp", "diastolic_bp",
                     "respiratory_rate", "spo2", "temperature_c",
                     "pain_score", "comorbidity_count"]

    work = df.copy()
    work[feature_cols] = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    work[feature_cols] = work[feature_cols].fillna(work[feature_cols].median())

    labels = work.apply(lambda r: compute_acuity_score(r)["score"], axis=1)

    model = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42)
    model.fit(work[feature_cols], labels)
    return model, feature_cols


def compute_ml_acuity(model, feature_cols, df: pd.DataFrame) -> pd.Series:
    """Predict acuity score with the trained ML model for each row of df."""
    work = df.copy()
    work[feature_cols] = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    work[feature_cols] = work[feature_cols].fillna(work[feature_cols].median())
    preds = model.predict(work[feature_cols])
    return pd.Series(np.clip(preds, 0, 100), index=df.index)


# ============================================================================
# 3. DETERIORATION TREND DETECTION
# ============================================================================

def detect_deterioration_trend(history_df: pd.DataFrame, score_col: str = "acuity_score") -> pd.DataFrame:
    """
    For each patient, look at their last 3 readings (by minutes_since_intake)
    and compute the slope (rate of change) of acuity score over that window.
    Returns a DataFrame sorted descending by slope — patients trending
    upward (worsening) fastest appear first. Only positive-slope patients
    are considered "on watch".

    Columns returned: patient_id, chief_complaint_category, last_score,
    slope_per_reading, readings_used
    """
    rows = []
    for pid, grp in history_df.groupby("patient_id"):
        grp = grp.sort_values("minutes_since_intake")
        last3 = grp.tail(3)
        if len(last3) < 2:
            continue
        x = last3["minutes_since_intake"].values.astype(float)
        y = last3[score_col].values.astype(float)
        # Simple linear slope (score change per reading interval).
        if len(set(x)) < 2:
            slope = 0.0
        else:
            slope = np.polyfit(x, y, 1)[0] * (x[-1] - x[0]) / max(1, len(x) - 1)
        rows.append({
            "patient_id": pid,
            "chief_complaint_category": last3["chief_complaint_category"].iloc[-1],
            "last_score": round(float(y[-1]), 1),
            "slope_per_reading": round(float(slope), 2),
            "readings_used": len(last3),
        })
    trend_df = pd.DataFrame(rows)
    if trend_df.empty:
        return trend_df
    return trend_df.sort_values("slope_per_reading", ascending=False).reset_index(drop=True)


# ============================================================================
# 4. LOCAL CLINICAL SUMMARY GENERATOR (offline, rule-based NLG)
# ============================================================================
#
# NOTE ON AI BACKEND: the original spec called for a cloud LLM (Gemini)
# to phrase this summary. Per the "fully offline, no API keys, no paid
# cloud services" requirement, that call is replaced with a deterministic,
# template-based natural-language generator running entirely on this
# machine. It ONLY restates numeric risk factors already computed above —
# it never infers a diagnosis, differential, or treatment plan.
# ============================================================================

def generate_clinical_summary(patient_row: pd.Series, acuity_result: dict, trend_row: pd.Series = None) -> str:
    """
    Produce a 3-4 sentence plain-English explanation of WHY a patient's
    acuity score is what it is, citing the specific contributing vitals
    and trend direction. Purely descriptive — no diagnosis or treatment
    suggestions are generated.
    """
    breakdown = acuity_result["breakdown"]
    score = acuity_result["score"]

    # Rank contributing factors by weighted point contribution.
    contributors = sorted(
        breakdown.items(),
        key=lambda kv: kv[1]["points"] * kv[1]["weight"],
        reverse=True,
    )
    top_factors = [f"{name} ({info['label']})" for name, info in contributors if info["points"] > 0][:3]

    tier = None  # filled by caller context if needed; summary stays score-based

    sentence1 = (
        f"Patient {patient_row['patient_id']} has a computed acuity score of {score}/100, "
        f"based on {int(patient_row.get('minutes_since_intake', 0))} minutes since intake."
    )

    if top_factors:
        sentence2 = "The largest contributors to this score are: " + "; ".join(top_factors) + "."
    else:
        sentence2 = "All monitored vital signs are currently within normal reference ranges."

    if trend_row is not None and not trend_row.empty:
        slope = trend_row.get("slope_per_reading", 0)
        if slope > 1.5:
            sentence3 = (
                f"Across the last {int(trend_row.get('readings_used', 0))} readings, the acuity score has been "
                f"rising at roughly {slope:+.1f} points per reading interval, indicating a worsening trend."
            )
        elif slope < -1.5:
            sentence3 = (
                f"Across the last {int(trend_row.get('readings_used', 0))} readings, the acuity score has been "
                f"falling at roughly {slope:+.1f} points per reading interval, indicating an improving trend."
            )
        else:
            sentence3 = "The acuity score has remained relatively stable across recent readings."
    else:
        sentence3 = "Insufficient reading history is available yet to characterize a trend."

    sentence4 = (
        "This summary restates computed numeric risk factors only; it does not "
        "represent a diagnosis or treatment recommendation and must be reviewed by a licensed clinician."
    )

    return " ".join([sentence1, sentence2, sentence3, sentence4])


# ============================================================================
# 5. RENDERING HELPERS
# ============================================================================

def badge_html(tier: str) -> str:
    cls = {"Routine": "badge-routine", "Urgent": "badge-urgent",
           "Emergent": "badge-emergent", "Critical": "badge-critical"}[tier]
    return f'<span class="badge {cls}">{tier.upper()}</span>'


def fmt_missing(val, unit=""):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return f"{val}{unit}"


def render_queue(latest_df: pd.DataFrame, thresholds: dict):
    """
    Render the 'Live Queue' tab: patient list auto-sorted by acuity score
    (descending), with color-coded urgency badges and a time-since-intake
    indicator. Handles missing vitals gracefully.
    """
    st.subheader("🚦 Live Queue — Sorted by Acuity")
    st.caption("Highest-risk patients surface to the top automatically. Badge colors reflect urgency tier.")

    queue = latest_df.copy()
    queue["urgency"] = queue["acuity_score"].apply(lambda s: urgency_tier(s, thresholds))
    queue = queue.sort_values("acuity_score", ascending=False).reset_index(drop=True)

    tier_counts = queue["urgency"].value_counts().reindex(URGENCY_TIERS, fill_value=0)
    cols = st.columns(4)
    for c, tier in zip(cols, URGENCY_TIERS):
        c.markdown(
            f'<div class="care-card"><span class="small-label">{tier}</span><br>'
            f'<span style="font-size:1.6rem;font-weight:800;color:{URGENCY_COLORS[tier]}">{tier_counts[tier]}</span></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    header_cols = st.columns([1.1, 0.7, 1.3, 1.7, 1, 1, 1, 1, 1.1, 1.2])
    headers = ["Patient", "Age", "Urgency", "Chief Complaint", "HR", "SBP/DBP", "RR", "SpO2", "Wait (min)", "Acuity"]
    for c, h in zip(header_cols, headers):
        c.markdown(f"**{h}**")

    for _, row in queue.iterrows():
        cols = st.columns([1.1, 0.7, 1.3, 1.7, 1, 1, 1, 1, 1.1, 1.2])
        cols[0].write(row["patient_id"])
        cols[1].write(fmt_missing(row.get("age")))
        cols[2].markdown(badge_html(row["urgency"]), unsafe_allow_html=True)
        cols[3].write(row.get("chief_complaint_category", "—"))
        cols[4].write(fmt_missing(row.get("heart_rate"), " bpm"))
        cols[5].write(f"{fmt_missing(row.get('systolic_bp'))}/{fmt_missing(row.get('diastolic_bp'))}")
        cols[6].write(fmt_missing(row.get("respiratory_rate"), "/min"))
        cols[7].write(fmt_missing(row.get("spo2"), "%"))
        wait = row.get("minutes_since_intake", 0)
        wait_flag = " ⏱️" if wait and wait > 120 else ""
        cols[8].write(f"{int(wait)}{wait_flag}")
        cols[9].write(f"{row['acuity_score']:.1f}")


# ============================================================================
# 6. STREAMLIT APP — SIDEBAR + TABS
# ============================================================================

def init_state():
    if "raw_df" not in st.session_state:
        st.session_state.raw_df = generate_patient_data(seed=7)
    if "seed_counter" not in st.session_state:
        st.session_state.seed_counter = 7


def build_scored_frames():
    """Compute rule-based + ML acuity scores over the full reading history."""
    raw_df = st.session_state.raw_df.copy()

    raw_df["acuity_score"] = raw_df.apply(lambda r: compute_acuity_score(r)["score"], axis=1)

    model, feature_cols = train_ml_model(raw_df)
    raw_df["ml_acuity_score"] = compute_ml_acuity(model, feature_cols, raw_df)
    # Blended score: primary transparent rule score, lightly informed by ML.
    raw_df["blended_score"] = (0.7 * raw_df["acuity_score"] + 0.3 * raw_df["ml_acuity_score"]).round(1)

    latest_df = (
        raw_df.sort_values("minutes_since_intake")
        .groupby("patient_id", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    latest_df["acuity_score"] = latest_df["blended_score"]
    return raw_df, latest_df


def sidebar_controls():
    st.sidebar.markdown("## 🩺 CareFlow Controls")

    st.sidebar.markdown("### AI Summary Backend")
    st.sidebar.info(
        "Running **fully offline** — clinical summaries are produced by a "
        "local, deterministic natural-language generator (no API key, no "
        "cloud calls, no paid services)."
    )

    st.sidebar.markdown("### Dataset")
    if st.sidebar.button("🔄 Regenerate synthetic patient data"):
        st.session_state.seed_counter += 1
        st.session_state.raw_df = generate_patient_data(seed=st.session_state.seed_counter)
        st.cache_resource.clear()
        st.rerun()

    n_patients = len(st.session_state.raw_df["patient_id"].unique())
    st.sidebar.caption(f"{n_patients} synthetic patients · simulated 6-hour shift")

    st.sidebar.markdown("### Acuity Thresholds")
    urgent_t = st.sidebar.slider("Urgent threshold", 10, 60, 25, 1)
    emergent_t = st.sidebar.slider("Emergent threshold", urgent_t + 1, 85, max(50, urgent_t + 1), 1)
    critical_t = st.sidebar.slider("Critical threshold", emergent_t + 1, 100, max(75, emergent_t + 1), 1)

    thresholds = {"urgent": urgent_t, "emergent": emergent_t, "critical": critical_t}

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Acuity model: rule-based early-warning-score logic (MEWS/NEWS2-inspired) "
        "blended 70/30 with a scikit-learn RandomForestRegressor trained on the "
        "same synthetic data, for demonstration purposes."
    )
    return thresholds


def tab_patient_detail(raw_df, latest_df, thresholds):
    st.subheader("📋 Patient Detail")
    pid = st.selectbox("Select patient", options=latest_df.sort_values("acuity_score", ascending=False)["patient_id"])

    patient_history = raw_df[raw_df["patient_id"] == pid].sort_values("minutes_since_intake")
    latest_row = patient_history.tail(1).iloc[0]
    acuity_result = compute_acuity_score(latest_row)
    tier = urgency_tier(acuity_result["score"], thresholds)

    trend_all = detect_deterioration_trend(raw_df, score_col="acuity_score")
    trend_row = trend_all[trend_all["patient_id"] == pid]
    trend_row = trend_row.iloc[0] if not trend_row.empty else None

    top_cols = st.columns([1, 1, 1, 1, 2])
    top_cols[0].metric("Age", fmt_missing(latest_row.get("age")))
    top_cols[1].metric("Comorbidities", int(latest_row.get("comorbidity_count", 0)))
    top_cols[2].metric("Wait (min)", int(latest_row.get("minutes_since_intake", 0)))
    top_cols[3].metric("Acuity Score", f"{acuity_result['score']:.1f}")
    top_cols[4].markdown(f"### {badge_html(tier)}", unsafe_allow_html=True)

    st.markdown(f"**Chief complaint:** {latest_row.get('chief_complaint_category', '—')}")

    # --- Vitals trend charts ---
    st.markdown("#### Vitals Trend Over Intake Window")
    vitals_to_plot = [
        ("heart_rate", "Heart Rate (bpm)", "#0B3C5D"),
        ("systolic_bp", "Systolic BP (mmHg)", "#1B7FA0"),
        ("respiratory_rate", "Respiratory Rate (/min)", "#2E9E6D"),
        ("spo2", "SpO2 (%)", "#5A7684"),
    ]
    chart_cols = st.columns(2)
    for i, (col, label, color) in enumerate(vitals_to_plot):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=patient_history["minutes_since_intake"], y=patient_history[col],
            mode="lines+markers", name=label, line=dict(color=color, width=2.5),
            connectgaps=True,
        ))
        fig.update_layout(
            title=label, height=260, margin=dict(l=10, r=10, t=40, b=10),
            plot_bgcolor="white", paper_bgcolor="white",
            xaxis_title="Minutes since intake", font=dict(color="#0B3C5D"),
        )
        chart_cols[i % 2].plotly_chart(fig, use_container_width=True)

    # --- Acuity score trend ---
    fig_score = go.Figure()
    fig_score.add_trace(go.Scatter(
        x=patient_history["minutes_since_intake"],
        y=patient_history.apply(lambda r: compute_acuity_score(r)["score"], axis=1),
        mode="lines+markers", line=dict(color="#B00020", width=3), name="Acuity Score",
    ))
    fig_score.update_layout(
        title="Acuity Score Trend", height=280, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", paper_bgcolor="white", xaxis_title="Minutes since intake",
        yaxis_title="Score (0-100)", font=dict(color="#0B3C5D"),
    )
    st.plotly_chart(fig_score, use_container_width=True)

    # --- Risk factor breakdown ---
    st.markdown("#### Contributing Risk Factors")
    bd = acuity_result["breakdown"]
    bd_df = pd.DataFrame([
        {"Factor": k, "Points": v["points"], "Weight": v["weight"],
         "Weighted Contribution": round(v["points"] * v["weight"], 2), "Detail": v["label"]}
        for k, v in bd.items()
    ]).sort_values("Weighted Contribution", ascending=False)

    fig_bar = px.bar(bd_df, x="Weighted Contribution", y="Factor", orientation="h",
                      color="Weighted Contribution", color_continuous_scale=["#2E9E6D", "#E0A800", "#B00020"])
    fig_bar.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10),
                           plot_bgcolor="white", paper_bgcolor="white", font=dict(color="#0B3C5D"))
    st.plotly_chart(fig_bar, use_container_width=True)
    st.dataframe(bd_df, use_container_width=True, hide_index=True)

    # --- Clinical summary (local, offline NLG) ---
    st.markdown("#### 🧾 Plain-English Clinical Summary")
    summary = generate_clinical_summary(latest_row, acuity_result, trend_row)
    st.markdown(f'<div class="care-card">{summary}</div>', unsafe_allow_html=True)


def tab_deterioration_watch(raw_df, thresholds):
    st.subheader("📈 Deterioration Watch")
    st.caption("Patients whose acuity score is trending upward over their last 3 readings, ranked by rate of change.")

    trend_df = detect_deterioration_trend(raw_df, score_col="acuity_score")
    if trend_df.empty:
        st.info("Not enough reading history yet to compute trends.")
        return

    worsening = trend_df[trend_df["slope_per_reading"] > 0.5].reset_index(drop=True)

    if worsening.empty:
        st.success("No patients currently show a meaningful upward acuity trend.")
    else:
        worsening["urgency"] = worsening["last_score"].apply(lambda s: urgency_tier(s, thresholds))
        for _, row in worsening.iterrows():
            c1, c2, c3, c4, c5 = st.columns([1, 1.6, 1, 1, 1])
            c1.markdown(f"**{row['patient_id']}**")
            c2.write(row["chief_complaint_category"])
            c3.markdown(badge_html(row["urgency"]), unsafe_allow_html=True)
            c4.write(f"Score: {row['last_score']}")
            c5.markdown(f"<span style='color:#B00020;font-weight:700;'>▲ {row['slope_per_reading']:+.1f}/reading</span>",
                        unsafe_allow_html=True)

    st.markdown("#### All Patients — Trend Slope Overview")
    fig = px.bar(trend_df, x="patient_id", y="slope_per_reading", color="slope_per_reading",
                 color_continuous_scale=["#2E9E6D", "#E0A800", "#B00020"])
    fig.update_layout(height=340, plot_bgcolor="white", paper_bgcolor="white",
                       font=dict(color="#0B3C5D"), xaxis_title="Patient", yaxis_title="Acuity slope / reading")
    st.plotly_chart(fig, use_container_width=True)


def tab_shift_overview(latest_df, thresholds):
    st.subheader("📊 Shift Overview")

    queue = latest_df.copy()
    queue["urgency"] = queue["acuity_score"].apply(lambda s: urgency_tier(s, thresholds))

    c1, c2, c3 = st.columns(3)
    c1.metric("Patients in queue", len(queue))
    c2.metric("Avg. wait-to-triage (min)", f"{queue['minutes_since_intake'].mean():.0f}")
    c3.metric("Avg. acuity score", f"{queue['acuity_score'].mean():.1f}")

    col1, col2 = st.columns(2)
    with col1:
        tier_counts = queue["urgency"].value_counts().reindex(URGENCY_TIERS, fill_value=0).reset_index()
        tier_counts.columns = ["Urgency", "Count"]
        fig_pie = px.pie(tier_counts, names="Urgency", values="Count",
                          color="Urgency", color_discrete_map=URGENCY_COLORS, hole=0.45,
                          title="Queue Composition by Urgency Tier")
        fig_pie.update_layout(paper_bgcolor="white", font=dict(color="#0B3C5D"))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        complaint_counts = queue["chief_complaint_category"].value_counts().reset_index()
        complaint_counts.columns = ["Chief Complaint", "Count"]
        fig_cc = px.bar(complaint_counts, x="Count", y="Chief Complaint", orientation="h",
                         color="Count", color_continuous_scale=["#D7E7EC", "#0B3C5D"],
                         title="Patients by Chief Complaint")
        fig_cc.update_layout(paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#0B3C5D"))
        st.plotly_chart(fig_cc, use_container_width=True)

    fig_wait = px.box(queue, x="urgency", y="minutes_since_intake",
                       category_orders={"urgency": URGENCY_TIERS},
                       color="urgency", color_discrete_map=URGENCY_COLORS,
                       title="Wait Time Distribution by Urgency Tier")
    fig_wait.update_layout(paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#0B3C5D"), showlegend=False)
    st.plotly_chart(fig_wait, use_container_width=True)


def main():
    init_state()

    st.title("🩺 CareFlow — Clinical Triage & Acuity Dashboard")
    st.markdown(f'<div class="disclaimer-banner">{DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)

    thresholds = sidebar_controls()
    raw_df, latest_df = build_scored_frames()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🚦 Live Queue", "📋 Patient Detail", "📈 Deterioration Watch", "📊 Shift Overview"]
    )
    with tab1:
        render_queue(latest_df, thresholds)
    with tab2:
        tab_patient_detail(raw_df, latest_df, thresholds)
    with tab3:
        tab_deterioration_watch(raw_df, thresholds)
    with tab4:
        tab_shift_overview(latest_df, thresholds)

    st.markdown(f'<div class="disclaimer-banner">{DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()