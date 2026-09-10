import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
import importlib
import hashlib
import subprocess
import sys
import time
import io

try:
    from trackers.text_analyzer import analyze_journal as analyze_journal_metrics
except ImportError:
    analyze_journal_metrics = None

from streamlit_autorefresh import st_autorefresh

# ==========================================================
# Mindtrace — Cognitive Load Monitoring
# ==========================================================

st.set_page_config(
    page_title="Mindtrace | Cognitive Monitoring",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ----------------------------------------------------------
# DESIGN TOKENS
# Palette inspired by clinical-grade observability tooling —
# deep ink surfaces, a signal teal for AI/data, and a restrained
# gold accent reserved for risk / attention states only.
# ----------------------------------------------------------
INK       = "#070A10"   # base background
PANEL     = "#0C121B"   # primary panel
PANEL_2   = "#111A26"   # secondary panel / hover
BORDER    = "rgba(255,255,255,0.08)"
TEXT_HI   = "#EAF0F6"
TEXT_MID  = "#9AA5B8"
TEXT_LOW  = "#5C6579"

TEAL      = "#33D6C0"   # primary signal / AI accent
TEAL_DIM  = "rgba(51,214,192,0.15)"
BLUE      = "#5B8DEF"   # secondary data accent
GOLD      = "#E8B04B"   # attention / premium accent, used sparingly

GREEN     = "#34D399"
AMBER     = "#F5C242"
ORANGE    = "#F2924B"
RED       = "#F0596B"

FONT_DISPLAY = "'Space Grotesk', sans-serif"
FONT_BODY    = "'Inter', sans-serif"
FONT_MONO    = "'JetBrains Mono', monospace"

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT_MID, family=FONT_BODY, size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    legend=dict(font=dict(color=TEXT_MID)),
)

def theme(fig, height=None):
    fig.update_layout(**PLOTLY_TEMPLATE)
    if height:
        fig.update_layout(height=height)
    return fig

def risk_color(value, low=30, mid=60, high=80):
    if value < low:
        return GREEN
    if value < mid:
        return AMBER
    if value < high:
        return ORANGE
    return RED

def fmt_delta(curr, prev):
    if prev is None:
        return None, "flat"
    diff = round(curr - prev, 1)
    if diff == 0:
        return "0.0", "flat"
    direction = "up" if diff > 0 else "down"
    return f"{'+' if diff > 0 else ''}{diff}", direction

# ---------- Load Data ----------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LIVE_PATH = DATA_DIR / "live_stress.csv"
REPORTS_DIR = BASE_DIR / "reports"

def read_csv(name, fallback_columns=None):
    path = DATA_DIR / name
    if not path.exists():
        return pd.DataFrame(columns=fallback_columns or [])
    return pd.read_csv(path)

def read_latest_metric(name):
    frame = read_csv(name)
    return frame.iloc[-1].to_dict() if not frame.empty else {}

dataset = read_csv("mindtrace_dataset.csv")
live_history = read_csv("live_stress.csv")
live_features = read_csv("live_features.csv")
browser = read_csv("browser_metrics.csv", ["Category", "Visit_Count", "Usage_Percentage"])
importance_path = MODEL_DIR / "feature_importance.csv"
importance = pd.read_csv(importance_path) if importance_path.exists() else pd.DataFrame()

if dataset.empty and live_history.empty:
    st.error("No MindTrace session data is available yet. Start the trackers and refresh this page.")
    st.stop()

latest = dataset.iloc[-1].copy() if not dataset.empty else pd.Series(dtype=object)
if not live_features.empty:
    latest = latest.combine_first(live_features.iloc[-1])
    latest.update(live_features.iloc[-1])
if not live_history.empty:
    latest = latest.combine_first(live_history.iloc[-1])
    latest.update(live_history.iloc[-1])

defaults = {
    "session_id": "live-session",
    "date": datetime.now().strftime("%Y-%m-%d"),
    "time": datetime.now().strftime("%H:%M:%S"),
    "stress_level": "Unknown",
    "stress_probability": 0.0,
    "burnout_risk_index": latest.get("burnout_risk", 0.0),
    "sentiment_label": "UNKNOWN",
    "word_count": 0,
    "avg_sentence_length": 0.0,
    "caps_ratio": 0.0,
    "exclamation_count": 0,
    "question_count": 0,
    "lexical_diversity": 0.0,
    "backspace_count": 0,
    "average_pause": 0.0,
    "average_key_hold": 0.0,
    "click_count": 0,
    "movement_entropy": 0.0,
}
for column, value in defaults.items():
    if column not in latest.index or pd.isna(latest[column]):
        latest[column] = value

previous = dataset.iloc[-2] if len(dataset) > 1 else None

prediction_status = "Waiting for live prediction engine"
live_age_seconds = None
live_nonzero_features = 0
if not live_history.empty:
    live_timestamp = pd.to_datetime(live_history.iloc[-1].get("timestamp"), errors="coerce")
    if pd.notna(live_timestamp):
        live_age_seconds = max(0.0, (pd.Timestamp.now() - live_timestamp).total_seconds())
    live_nonzero_features = sum(
        float(value) != 0
        for column, value in live_features.iloc[-1].items()
        if column not in {"timestamp", "distraction_score"}
        and pd.notna(value)
    ) if not live_features.empty else 0
    if live_age_seconds is not None and live_age_seconds <= 15:
        prediction_status = "Live prediction engine online"
    else:
        prediction_status = f"Live prediction stale ({live_age_seconds:.0f}s old)"

last_updated = datetime.now()
live_paths = [path for path in (LIVE_PATH, DATA_DIR / "live_features.csv") if path.exists()]
if live_paths:
    last_updated = max(datetime.fromtimestamp(path.stat().st_mtime) for path in live_paths)

stress = latest["stress_level"]
confidence = float(latest["stress_probability"])
burnout = float(latest["burnout_risk_index"])

def compute_focus(row):
    score = (
        row["productivity_ratio"]
        + row["coding_ratio"]
        + row["education_ratio"]
        - row["social_media_ratio"] * 0.4
    )
    return round(max(0, min(score, 100)), 1)

def compute_distraction(row):
    return round(max(0, min(
        float(row.get("social_media_ratio", 0))
        + float(row.get("entertainment_ratio", 0))
        + float(row.get("shopping_ratio", 0)), 100
    )), 1)

def build_forecast(history, value_column="burnout_risk_index"):
    values = pd.to_numeric(history[value_column], errors="coerce").dropna().tail(12)
    current = float(values.iloc[-1]) if not values.empty else 0.0
    trend = float(values.diff().tail(5).mean()) if len(values) > 1 else 0.0
    horizons = [15, 30, 45, 60]
    return pd.DataFrame({
        "Minutes ahead": horizons,
        "Projected Burnout Risk": [round(max(0, min(current + trend * (minute / 15), 100)), 1) for minute in horizons]
    })

def wellness_report_text():
    return "\n".join([
        "MINDTRACE WELLNESS REPORT",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"Session: {latest['session_id']}",
        f"Stress level: {stress}",
        f"Stress probability: {confidence:.1f}%",
        f"Burnout risk: {burnout:.1f}/100",
        f"Focus score: {focus_score:.1f}%",
        f"Distraction score: {compute_distraction(latest):.1f}%",
        f"Typing speed: {float(latest['typing_speed']):.1f}",
        f"Mouse speed: {float(latest['mouse_speed']):.1f}",
        f"Scroll velocity: {float(latest['scroll_velocity']):.1f}",
        f"Sentiment: {latest['sentiment_label']} ({float(latest['sentiment_score']):.2f})",
        "\nRecommendations:",
        "Take a short break when readings remain elevated. Review the behavioural charts with your own context.",
    ])

def wellness_pdf():
    try:
        reportlab_pages = __import__("reportlab.lib.pagesizes", fromlist=["letter"])
        reportlab_styles = __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"])
        reportlab_units = __import__("reportlab.lib.units", fromlist=["inch"])
        reportlab_flowables = __import__("reportlab.platypus", fromlist=["Paragraph"])
        colors = __import__("reportlab.lib.colors", fromlist=["HexColor"])
        letter = reportlab_pages.letter
        getSampleStyleSheet = reportlab_styles.getSampleStyleSheet
        inch = reportlab_units.inch
        Paragraph = reportlab_flowables.Paragraph
        SimpleDocTemplate = reportlab_flowables.SimpleDocTemplate
        Spacer = reportlab_flowables.Spacer
        Table = reportlab_flowables.Table
        TableStyle = reportlab_flowables.TableStyle
        PageBreak = reportlab_flowables.PageBreak
    except ImportError:
        return None
    output = io.BytesIO()
    document = SimpleDocTemplate(output, pagesize=letter, rightMargin=0.6 * inch, leftMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    story = [Paragraph("Mindtrace Wellness Report", styles["Title"]), Paragraph(f"Generated {datetime.now():%d %B %Y, %H:%M}", styles["Normal"]), Spacer(1, 18)]
    rows = [
        ["Reading", "Value"], ["Stress level", str(stress)], ["Stress probability", f"{confidence:.1f}%"],
        ["Burnout risk", f"{burnout:.1f}/100"], ["Focus score", f"{focus_score:.1f}%"],
        ["Distraction score", f"{compute_distraction(latest):.1f}%"], ["Sentiment", str(latest["sentiment_label"])],
    ]
    table = Table(rows, colWidths=[2.4 * inch, 2.4 * inch])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172238")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey), ("PADDING", (0, 0), (-1, -1), 8)]))
    story.extend([table, Spacer(1, 20), Paragraph("Behaviour summary", styles["Heading2"]), Paragraph(f"Typing speed {float(latest['typing_speed']):.1f}; mouse speed {float(latest['mouse_speed']):.1f}; late-night activity {float(latest['late_night_ratio']):.1f}%.", styles["BodyText"]), Spacer(1, 14), Paragraph("Wellness note", styles["Heading2"]), Paragraph("These behavioural indicators are for reflection and are not a medical diagnosis. Consider a break and personal context when interpreting them.", styles["BodyText"]), PageBreak(), Paragraph("Recommendations", styles["Heading1"]), Paragraph("Take a short break when readings remain elevated. Try guided breathing, hydration, and a focused work block after you reset.", styles["BodyText"])])
    document.build(story)
    return output.getvalue()

def live_accuracy_data():
    predictions = read_csv("live_stress.csv")
    truth = read_csv("live_ground_truth.csv")
    if predictions.empty or truth.empty:
        return pd.DataFrame()
    required_prediction = {"timestamp", "stress_level"}
    required_truth = {"timestamp", "ground_truth_stress_level"}
    if not required_prediction.issubset(predictions.columns) or not required_truth.issubset(truth.columns):
        return pd.DataFrame()
    evaluated = predictions[list(required_prediction)].merge(
        truth[list(required_truth)].drop_duplicates("timestamp", keep="last"),
        on="timestamp",
        how="inner",
    )
    if evaluated.empty:
        return evaluated
    evaluated = evaluated.rename(columns={
        "stress_level": "Predicted",
        "ground_truth_stress_level": "Actual",
    })
    evaluated["Correct"] = evaluated["Predicted"] == evaluated["Actual"]
    evaluated["Sample"] = range(1, len(evaluated) + 1)
    evaluated["Cumulative accuracy"] = evaluated["Correct"].expanding().mean() * 100
    return evaluated

def analyze_journal(text):
    lowered = text.lower()
    emotion_terms = {
        "Overwhelmed": ["overwhelmed", "too much", "can't cope", "cannot cope", "bunked", "assignments"],
        "Anxious": ["anxious", "anxiety", "worried", "worry", "nervous", "panic", "placement"],
        "Frustrated": ["frustrat", "stuck", "annoy", "irritat", "difficult", "bothered"],
        "Burnt Out": ["burnt out", "burned out", "exhaust", "drained", "fatigue", "sleepy", "slept"],
        "Sad": ["sad", "down", "lonely", "upset", "cry", "unhappy"],
        "Angry": ["angry", "furious", "hate", "argument", "argued", "rage"],
        "Happy": ["happy", "good", "glad", "joy", "proud", "smile", "enjoyed"],
        "Calm": ["calm", "peaceful", "relaxed", "okay", "fine", "rested"],
        "Excited": ["excited", "looking forward", "thrilled", "celebrat"],
    }
    detected = [label for label, terms in emotion_terms.items() if any(term in lowered for term in terms)]
    if not detected:
        detected = ["Neutral"]
    confidence_score = round(min(0.55 + (0.08 * len(detected)) + min(len(text), 500) / 5000, 0.92), 2)
    safety_terms = ["hopeless", "don't want to do anything anymore", "do not want to do anything anymore", "can't go on", "cannot go on", "end my life", "hurt myself"]
    safety_flag = any(term in lowered for term in safety_terms)
    return detected, confidence_score, safety_flag

def journal_sentiment(text):
    positive = ("happy", "good", "glad", "proud", "calm", "relaxed", "excited", "enjoyed", "smile")
    negative = ("sad", "bad", "stress", "stressed", "anxious", "worried", "tired", "exhausted", "frustrat", "annoy", "angry", "overwhelmed", "lonely")
    lowered = text.lower()
    positive_hits = sum(term in lowered for term in positive)
    negative_hits = sum(term in lowered for term in negative)
    return round(max(0, min(1, 0.5 + ((positive_hits - negative_hits) * 0.1))), 2)

def companion_response(journal, metrics, emotions, safety_flag):
    focus = float(metrics["focus"])
    distraction = float(metrics["distraction"])
    burnout_value = float(metrics["burnout"])
    stress_value = float(metrics["stress_probability"])
    clean_journal = " ".join(journal.strip().split())
    journal_excerpt = clean_journal if len(clean_journal) <= 120 else f"{clean_journal[:117]}..."
    reflection = f"You wrote, \"{journal_excerpt}\". It sounds like you may be carrying {', '.join(emotions[:-1]) + ' and ' + emotions[-1] if len(emotions) > 1 else emotions[0].lower()} today. Thank you for putting that into words."
    insights = [
        f"MindTrace currently reads {metrics['stress_level'].lower()} stress with {stress_value:.1f}% stress probability.",
        f"Your focus score is {focus:.1f}% and burnout risk is {burnout_value:.1f}/100.",
    ]
    suggestions = ["Try four slow breaths, with a longer exhale than inhale.", "Drink some water and step away from the screen for five minutes."]
    if distraction > focus:
        insights.append(f"Distraction is currently higher than focused activity ({distraction:.1f}% vs {focus:.1f}%), which may make concentration feel harder.")
        suggestions.append("Use one 25-minute focus block with distracting tabs closed.")
    if float(metrics["keyboard_idle"]) > 0.2 or "tired" in journal.lower() or "exhausted" in journal.lower():
        insights.append("Your keyboard pattern includes longer idle pauses, which can be consistent with fatigue or interrupted attention.")
        suggestions.append("Take a posture and stretch break before the next task.")
    if float(metrics["late_night"]) > 20 or "sleep" in journal.lower() or "slept" in journal.lower():
        suggestions.append("Protect tonight's wind-down time and reduce late-night screen use where possible.")
    if "class" in journal.lower() or "assignment" in journal.lower() or "college" in journal.lower():
        insights.append("Your journal mentions academic workload, so breaking the next task into one small step may feel more manageable.")
        suggestions.append("Choose one assignment milestone and work on it for just ten minutes before reassessing.")
    suggestions = suggestions[:4]
    safety = ""
    if safety_flag:
        safety = "\n\nBecause you mentioned something that sounds especially heavy, please contact someone you trust or a mental health professional today. If you may be in immediate danger, contact local emergency services or a crisis line in your area."
    response = (
        f"**Emotional Reflection**\n\n{reflection}\n\n"
        f"**MindTrace Insights**\n\n" + "\n".join(f"- {item}" for item in insights) + "\n\n"
        f"**Personalized Wellness Suggestions**\n\n" + "\n".join(f"- {item}" for item in suggestions) + "\n\n"
        f"**Positive Encouragement**\n\nYou do not have to solve everything at once. One small, kind next step is enough.{safety}"
    )
    return response

focus_score = compute_focus(latest)
focus_prev = compute_focus(previous) if previous is not None else None
burnout_prev = float(previous["burnout_risk_index"]) if previous is not None else None
confidence_prev = float(previous["stress_probability"]) if previous is not None else None
live_latest = live_history.iloc[-1] if not live_history.empty else latest

# ----------------------------------------------------------
# GLOBAL CSS
# ----------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

html, body, [class*="css"] {{
    font-family: {FONT_BODY};
}}

.stApp {{
    background:
        radial-gradient(circle at 15% 0%, rgba(51,214,192,0.07), transparent 40%),
        radial-gradient(circle at 85% 15%, rgba(91,141,239,0.06), transparent 45%),
        {INK};
    color: {TEXT_HI};
}}

[data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
[data-testid="stSidebar"] {{
    background: {PANEL};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{ color: {TEXT_MID}; }}
[data-testid="stSidebar"] [data-testid="stButton"] {{ margin: 0 0 5px 0; }}
[data-testid="stSidebar"] [data-testid="stButton"] button {{
    width: 100%;
    min-height: 42px;
    justify-content: flex-start;
    padding: 0 14px;
    border: 1px solid transparent;
    border-radius: 9px;
    background: transparent;
    color: {TEXT_MID};
    font-family: {FONT_DISPLAY};
    font-size: 14px;
    font-weight: 500;
    text-align: left;
    transition: background 0.2s ease, border-color 0.2s ease, color 0.2s ease;
}}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {{
    background: rgba(255,255,255,0.05);
    border-color: {BORDER};
    color: {TEXT_HI};
}}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {{
    background: rgba(51,214,192,0.12);
    border-color: rgba(51,214,192,0.3);
    color: {TEAL};
}}

::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-track {{ background: {INK}; }}
::-webkit-scrollbar-thumb {{ background: #232B38; border-radius: 8px; }}

/* ---------- Top signal bar ---------- */
.signal-bar {{
    height: 3px;
    width: 100%;
    border-radius: 3px;
    margin-bottom: 22px;
    background: linear-gradient(90deg, {TEAL}, {BLUE}, {GOLD}, {TEAL});
    background-size: 300% 100%;
    animation: flow 6s linear infinite;
}}
@keyframes flow {{
    0% {{ background-position: 0% 50%; }}
    100% {{ background-position: 300% 50%; }}
}}

/* ---------- Hero ---------- */
.hero {{
    padding: 26px 32px;
    border-radius: 18px;
    background: linear-gradient(135deg, {PANEL} 0%, {PANEL_2} 100%);
    border: 1px solid {BORDER};
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
}}
.hero::before {{
    content: "";
    position: absolute;
    top: -60%; right: -10%;
    width: 320px; height: 320px;
    background: radial-gradient(circle, {TEAL_DIM}, transparent 70%);
    pointer-events: none;
}}
.hero-eyebrow {{
    font-family: {FONT_MONO};
    font-size: 11px;
    letter-spacing: 3px;
    color: {TEAL};
    text-transform: uppercase;
    margin-bottom: 8px;
}}
.hero h1 {{
    font-family: {FONT_DISPLAY};
    color: {TEXT_HI};
    font-size: 34px;
    font-weight: 700;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}}
.hero p {{
    color: {TEXT_MID};
    font-size: 14.5px;
    margin: 0 0 16px 0;
    max-width: 640px;
}}
.tag {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 20px;
    background: rgba(255,255,255,0.04);
    border: 1px solid {BORDER};
    color: {TEXT_MID};
    font-family: {FONT_MONO};
    font-size: 11px;
    letter-spacing: 0.5px;
    margin-right: 8px;
}}
.dot {{
    width: 6px; height: 6px; border-radius: 50%;
    background: {TEAL};
    box-shadow: 0 0 8px {TEAL};
    display: inline-block;
}}

/* ---------- Cards ---------- */
.card {{
    background: {PANEL};
    border: 1px solid {BORDER};
    padding: 18px 20px;
    border-radius: 16px;
    margin-bottom: 14px;
    transition: border-color 0.2s ease;
}}
.card:hover {{ border-color: rgba(255,255,255,0.16); }}

.kpi-label {{
    font-family: {FONT_MONO};
    font-size: 10.5px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: {TEXT_LOW};
    margin-bottom: 10px;
}}
.kpi-value {{
    font-family: {FONT_MONO};
    font-size: 30px;
    font-weight: 700;
    color: {TEXT_HI};
    line-height: 1;
}}
.kpi-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
}}
.kpi-delta {{
    font-family: {FONT_MONO};
    font-size: 12px;
    padding: 3px 8px;
    border-radius: 6px;
}}
.delta-up {{ color: {RED}; background: rgba(240,89,107,0.12); }}
.delta-down {{ color: {GREEN}; background: rgba(52,211,153,0.12); }}
.delta-flat {{ color: {TEXT_LOW}; background: rgba(255,255,255,0.04); }}
.kpi-border-top {{ border-top: 2px solid var(--accent); }}

/* ---------- Section titles ---------- */
.section-title {{
    font-family: {FONT_DISPLAY};
    font-size: 19px;
    font-weight: 600;
    color: {TEXT_HI};
    margin: 6px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}}
.section-title .idx {{
    font-family: {FONT_MONO};
    font-size: 12px;
    color: {TEAL};
    border: 1px solid {TEAL_DIM};
    background: {TEAL_DIM};
    padding: 2px 8px;
    border-radius: 6px;
}}

/* ---------- Recommendations ---------- */
.recommend {{
    background: linear-gradient(135deg, {PANEL} 0%, {PANEL_2} 100%);
    padding: 18px 20px;
    border-radius: 14px;
    border-left: 3px solid {GOLD};
    color: {TEXT_HI};
    font-size: 14px;
    margin-bottom: 10px;
}}
.companion-panel {{
    background: linear-gradient(145deg, rgba(40,30,74,0.72), rgba(13,20,36,0.9));
    border: 1px solid rgba(139,92,246,0.28);
    box-shadow: 0 18px 50px rgba(8,8,20,0.3);
    border-radius: 20px;
    padding: 18px;
}}
.companion-panel h3 {{ color: {TEXT_HI}; margin: 0 0 6px 0; }}
[data-testid="stChatMessage"] {{ border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; margin-bottom: 8px; }}

/* ---------- Streamlit widget overrides ---------- */
div[data-testid="stMetricValue"] {{
    font-family: {FONT_MONO};
    color: {TEXT_HI};
}}
div[data-testid="stMetricLabel"] {{
    font-family: {FONT_MONO};
    color: {TEXT_LOW};
    letter-spacing: 1px;
    text-transform: uppercase;
    font-size: 10.5px;
}}
div[data-testid="stProgress"] > div > div > div {{
    background: linear-gradient(90deg, {TEAL}, {BLUE}) !important;
}}
div[data-testid="stProgress"] > div > div {{
    background: rgba(255,255,255,0.06) !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    font-family: {FONT_MONO};
    font-size: 12.5px;
    letter-spacing: 0.5px;
    color: {TEXT_LOW};
    padding: 10px 16px;
}}
.stTabs [aria-selected="true"] {{
    color: {TEAL} !important;
    border-bottom: 2px solid {TEAL} !important;
}}
hr {{ border-color: {BORDER}; }}
[data-testid="stCaptionContainer"] {{ color: {TEXT_LOW}; font-family: {FONT_MONO}; }}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style='font-family:{FONT_DISPLAY}; font-size:20px; font-weight:700; color:{TEXT_HI}; margin-bottom:2px;'>
        ◈ Mindtrace
    </div>
    <div style='font-family:{FONT_MONO}; font-size:11px; color:{TEXT_LOW}; letter-spacing:1px; margin-bottom:22px;'>
        PERSONAL WELLBEING MONITOR
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"{prediction_status} · {live_nonzero_features} active features")

    sections = [
        ("Overview", "⌂"),
        ("Live Monitoring", "◉"),
        ("Behaviour Analytics", "◌"),
        ("NLP Analysis", "✎"),
        ("Explainable AI", "◇"),
        ("Wellness Center", "✦"),
        ("Reports", "▤"),
        ("Settings", "⚙"),
    ]
    if "active_section" not in st.session_state:
        st.session_state.active_section = "Overview"
    st.markdown(f"<div class='kpi-label'>Workspace</div>", unsafe_allow_html=True)
    for section_name, icon in sections:
        if st.button(
            f"{icon}  {section_name}",
            key=f"nav_{section_name.lower()}",
            type="primary" if st.session_state.active_section == section_name else "secondary",
        ):
            st.session_state.active_section = section_name
            st.rerun()
    active_section = st.session_state.active_section

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<div class='kpi-label'>Live Feed</div>", unsafe_allow_html=True)
    live_mode = st.toggle("Auto-refresh data", value=True)
    refresh_seconds = st.select_slider("Refresh interval", options=[5, 10, 30, 60], value=5, format_func=lambda value: f"Every {value}s")
    if live_mode:
        st_autorefresh(interval=refresh_seconds * 1000, key="mindtrace_live_refresh")
    st.caption(f"Last file update · {last_updated.strftime('%H:%M:%S')}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<div class='kpi-label'>Current Status</div>", unsafe_allow_html=True)
    status_color = risk_color(confidence)
    status_label = {
        "Low": "LOW STRESS",
        "Moderate": "MODERATE STRESS",
        "High": "HIGH STRESS",
    }.get(str(stress), "STRESS CHECK")
    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:8px; font-family:{FONT_MONO}; font-size:13px; color:{TEXT_HI};'>
        <span style='width:9px; height:9px; border-radius:50%; background:{status_color}; box-shadow:0 0 8px {status_color}; display:inline-block;'></span>
        {status_label}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.caption(f"Rendered {datetime.now().strftime('%d %b %Y · %H:%M')}")

# ----------------------------------------------------------
# HERO
# ----------------------------------------------------------
st.markdown("<div class='signal-bar'></div>", unsafe_allow_html=True)

st.markdown(f"""
<div class='hero'>
    <div class='hero-eyebrow'>REAL-TIME BEHAVIOURAL ANALYTICS</div>
    <h1>Mindtrace | Stress &amp; Burnout Monitor</h1>
    <p>Mindtrace fuses keystroke dynamics, mouse kinetics, browser activity and writing style
    through a multi-model pipeline to surface early signs of cognitive strain — privately, on-device.</p>
    <span class='tag'><span class='dot'></span> LIVE ANALYSIS</span>
    <span class='tag'>PERSONAL INSIGHTS</span>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div style='display:flex; justify-content:space-between; align-items:center; gap:16px; margin:-8px 0 18px 0; color:{TEXT_LOW}; font-family:{FONT_MONO}; font-size:11px;'>
    <span>SESSION {latest['session_id']} · {latest['date']} {latest['time']}</span>
    <span>FEED UPDATED {last_updated.strftime('%H:%M:%S')} · {len(dataset)} {'RECORD' if len(dataset) == 1 else 'RECORDS'}</span>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# KPI ROW
# ----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)

kpi_defs = [
    (c1, "Stress Level", stress, None, None, TEAL, False),
    (c2, "Burnout Risk", f"{burnout}", burnout, burnout_prev, risk_color(burnout), True),
    (c3, "Focus Score", f"{focus_score}%", focus_score, focus_prev, BLUE, False),
    (c4, "Model Confidence", f"{confidence:.1f}%", confidence, confidence_prev, GOLD, False),
]

for col, label, display_val, raw_val, prev_val, accent, invert in kpi_defs:
    with col:
        delta_html = "<span class='kpi-delta delta-flat'>BASELINE</span>"
        if raw_val is not None and prev_val is not None:
            dtxt, direction = fmt_delta(raw_val, prev_val)
            css_dir = direction
            if invert and direction != "flat":
                css_dir = "down" if direction == "up" else "up"
            delta_html = f"<span class='kpi-delta delta-{css_dir}'>{dtxt}</span>"
        st.markdown(f"""
        <div class='card' style='border-top: 2px solid {accent};'>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-row'>
                <div class='kpi-value'>{display_val}</div>
                {delta_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------- OVERVIEW ----------
if active_section == "Overview":
    g1, g2 = st.columns(2)

    with g1:
        burnout_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=burnout,
            number={'font': {'family': FONT_MONO, 'color': TEXT_HI, 'size': 36}},
            title={'text': "Burnout Risk Index", 'font': {'family': FONT_BODY, 'color': TEXT_MID, 'size': 14}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': TEXT_LOW, 'tickfont': {'color': TEXT_LOW, 'size': 10}},
                'bar': {'color': TEAL, 'thickness': 0.28},
                'bgcolor': "rgba(255,255,255,0.03)",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 30], 'color': "rgba(52,211,153,0.18)"},
                    {'range': [30, 60], 'color': "rgba(245,194,66,0.18)"},
                    {'range': [60, 80], 'color': "rgba(242,146,75,0.18)"},
                    {'range': [80, 100], 'color': "rgba(240,89,107,0.18)"},
                ],
                'threshold': {'line': {'color': RED, 'width': 2}, 'thickness': 0.8, 'value': 80}
            }
        ))
        theme(burnout_fig, height=320)
        st.plotly_chart(burnout_fig, width="stretch")

    with g2:
        focus_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=focus_score,
            number={'font': {'family': FONT_MONO, 'color': TEXT_HI, 'size': 36}},
            title={'text': "Focus Score", 'font': {'family': FONT_BODY, 'color': TEXT_MID, 'size': 14}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': TEXT_LOW, 'tickfont': {'color': TEXT_LOW, 'size': 10}},
                'bar': {'color': BLUE, 'thickness': 0.28},
                'bgcolor': "rgba(255,255,255,0.03)",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 40], 'color': "rgba(240,89,107,0.18)"},
                    {'range': [40, 70], 'color': "rgba(245,194,66,0.18)"},
                    {'range': [70, 100], 'color': "rgba(52,211,153,0.18)"},
                ],
            }
        ))
        theme(focus_fig, height=320)
        st.plotly_chart(focus_fig, width="stretch")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("<div class='section-title'><span class='idx'>01</span>Browser Behaviour</div>", unsafe_allow_html=True)
        pie = px.pie(
            browser, names="Category", values="Visit_Count", hole=0.62,
            color_discrete_sequence=[TEAL, BLUE, GOLD, "#7C8CE0", "#3A4A63", "#26313F"]
        )
        pie.update_traces(textfont=dict(color=TEXT_HI, family=FONT_BODY), marker=dict(line=dict(color=INK, width=2)))
        theme(pie, height=340)
        st.plotly_chart(pie, width="stretch")

    with col2:
        st.markdown("<div class='section-title'><span class='idx'>02</span>Productivity Breakdown</div>", unsafe_allow_html=True)
        ratios = pd.DataFrame({
            "Behaviour": ["Productivity", "Coding", "Education", "Social Media", "Entertainment", "Late Night"],
            "Percentage": [
                latest["productivity_ratio"], latest["coding_ratio"], latest["education_ratio"],
                latest["social_media_ratio"], latest["entertainment_ratio"], latest["late_night_ratio"]
            ]
        })
        bar = px.bar(
            ratios, x="Percentage", y="Behaviour", orientation="h",
            color="Percentage", color_continuous_scale=[PANEL_2, TEAL]
        )
        bar.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        theme(bar, height=340)
        st.plotly_chart(bar, width="stretch")

    st.markdown("<div class='section-title'><span class='idx'>03</span>Focus &amp; Distraction</div>", unsafe_allow_html=True)
    focus_value = compute_focus(latest)
    distraction_value = compute_distraction(latest)
    score_left, score_right = st.columns(2)
    with score_left:
        score_data = pd.DataFrame({"Score": [focus_value, max(0, 100 - focus_value)], "Part": ["Focus", "Remaining"]})
        focus_donut = px.pie(score_data, values="Score", names="Part", hole=0.72, color="Part", color_discrete_map={"Focus": TEAL, "Remaining": PANEL_2})
        focus_donut.update_layout(title="Focus score", showlegend=False, annotations=[{"text": f"{focus_value:.0f}%", "showarrow": False, "font": {"size": 26, "color": TEXT_HI}}])
        theme(focus_donut, height=260)
        st.plotly_chart(focus_donut, width="stretch")
    with score_right:
        distraction_data = pd.DataFrame({"Score": [distraction_value, max(0, 100 - distraction_value)], "Part": ["Distraction", "Remaining"]})
        distraction_donut = px.pie(distraction_data, values="Score", names="Part", hole=0.72, color="Part", color_discrete_map={"Distraction": RED, "Remaining": PANEL_2})
        distraction_donut.update_layout(title="Distraction score", showlegend=False, annotations=[{"text": f"{distraction_value:.0f}%", "showarrow": False, "font": {"size": 26, "color": TEXT_HI}}])
        theme(distraction_donut, height=260)
        st.plotly_chart(distraction_donut, width="stretch")

    forecast = build_forecast(live_history)
    forecast_fig = px.line(forecast, x="Minutes ahead", y="Projected Burnout Risk", markers=True)
    forecast_fig.update_traces(line=dict(color=GOLD, width=3), marker=dict(size=8, color=GOLD))
    forecast_fig.update_yaxes(range=[0, 100], title="Risk score")
    forecast_fig.update_xaxes(title="Projection window")
    theme(forecast_fig, height=300)
    st.markdown("<div class='section-title'><span class='idx'>04</span>Projected Burnout Risk</div>", unsafe_allow_html=True)
    st.plotly_chart(forecast_fig, width="stretch")

    st.markdown("<div class='section-title'><span class='idx'>05</span>Screen &amp; Sleep Habits</div>", unsafe_allow_html=True)
    sleep_cols = st.columns(3)
    sleep_cols[0].metric("Late-night activity", f"{float(latest['late_night_ratio']):.1f}%")
    sleep_cols[1].metric("Productive browsing", f"{float(latest['productivity_ratio']):.1f}%")
    sleep_cols[2].metric("Night owl score", f"{min(float(latest['late_night_ratio']) * 2, 100):.1f}/100")

# ---------- LIVE MONITORING ----------
if active_section == "Live Monitoring":

    st.markdown("## 🟢 Live Cognitive Stress Monitoring")

    LIVE_FILE = DATA_DIR / "live_stress.csv"

    if not LIVE_FILE.exists():
        st.warning("Waiting for live tracker data...")
        st.stop()

    live = pd.read_csv(LIVE_FILE)

    if live.empty:
        st.warning("No live predictions available.")
        st.stop()

    # The live predictor uses burnout_risk; older dashboard rows used the longer name.
    if "burnout_risk" in live.columns:
        if "burnout_risk_index" not in live.columns:
            live["burnout_risk_index"] = live["burnout_risk"]
        else:
            live["burnout_risk_index"] = live["burnout_risk_index"].fillna(live["burnout_risk"])

    numeric_columns = [
        "stress_probability", "burnout_risk_index", "focus_score",
        "typing_speed", "mouse_speed", "scroll_velocity",
        "keyboard_idle_ratio", "mouse_idle_ratio",
    ]
    for column in numeric_columns:
        if column in live.columns:
            live[column] = pd.to_numeric(live[column], errors="coerce").fillna(0)

    latest = live.iloc[-1]

    # ---------- Live KPI Cards ----------
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Stress Probability",
        f"{latest['stress_probability']:.1f}%"
    )

    c2.metric(
        "Stress Level",
        latest["stress_level"]
    )

    c3.metric(
        "Burnout Risk",
        f"{latest['burnout_risk_index']:.1f}/100"
    )

    c4.metric(
        "Focus Score",
        f"{latest['focus_score']:.1f}%"
    )

    st.caption(f"Last Updated: {latest['timestamp']}")

    # ---------- Stress Timeline ----------
    live["timestamp"] = pd.to_datetime(live["timestamp"])

    graph = live.tail(60)

    fig = px.line(
        graph,
        x="timestamp",
        y="stress_probability",
        markers=True,
        title="Live Stress Probability"
    )

    fig.update_traces(
        line_color="#00E5FF",
        line_width=4,
        marker=dict(size=5)
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_range=[0,100],
        xaxis_title="Time",
        yaxis_title="Stress %",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------- Behaviour Signals ----------
    st.markdown("### Live Behaviour Signals")

    behaviour = graph.melt(
        id_vars="timestamp",
        value_vars=[
            "typing_speed",
            "mouse_speed",
            "scroll_velocity",
            "keyboard_idle_ratio",
            "mouse_idle_ratio",
        ],
        var_name="Signal",
        value_name="Value"
    )

    fig2 = px.line(
        behaviour,
        x="timestamp",
        y="Value",
        color="Signal"
    )

    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ---------- Current Live Inputs ----------
    st.markdown("### Live Behaviour Snapshot")

    k1, k2, k3 = st.columns(3)

    k1.metric("Typing Speed", f"{latest['typing_speed']:.1f} WPM")
    k2.metric("Mouse Speed", f"{latest['mouse_speed']:.0f}px/sec")
    k3.metric("Scroll Velocity", f"{latest['scroll_velocity']:.1f}")

    k4, k5 = st.columns(2)

    k4.metric(
        "Keyboard Idle Ratio",
        f"{latest['keyboard_idle_ratio']:.2f}"
    )

    k5.metric(
        "Mouse Idle Ratio",
        f"{latest['mouse_idle_ratio']:.2f}"
    )

    # ---------- Stress Gauge ----------
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(latest["stress_probability"]),
        title={"text": "Current Stress Level"},
        gauge={
            "axis": {"range":[0,100]},
            "bar":{"color":"#00E5FF"},
            "steps":[
                {"range":[0,30],"color":"#1B5E20"},
                {"range":[30,60],"color":"#FBC02D"},
                {"range":[60,80],"color":"#EF6C00"},
                {"range":[80,100],"color":"#B71C1C"},
            ]
        }
    ))

    gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=300
    )

    st.plotly_chart(gauge, use_container_width=True)
    st.markdown("### Tracker Status")

tracker_files = {
    "⌨ Keyboard": "keyboard_metrics.csv",
    "🖱 Mouse": "mouse_metrics.csv",
    "🌐 Browser": "browser_summary.csv",
    "🧠 NLP": "text_metrics.csv",
    "🤖 Prediction": "live_stress.csv",
}

cols = st.columns(len(tracker_files))

for col, (name, file) in zip(cols, tracker_files.items()):
    path = DATA_DIR / file

    if path.exists():
        t = datetime.fromtimestamp(path.stat().st_mtime)

        status = "🟢 Running"

        col.success(status)
        col.caption(name)
        col.caption(t.strftime("%H:%M:%S"))

    else:
        col.error("Offline")
        col.caption(name)
# ---------- BEHAVIOUR ----------
if active_section == "Behaviour Analytics":
    left, right = st.columns(2)

    with left:
        st.markdown("<div class='section-title'><span class='idx'>⌨</span>Keyboard Behaviour</div>", unsafe_allow_html=True)
        st.progress(min(latest["typing_speed"] / 150, 1.0), text=f"Typing Speed — {latest['typing_speed']:.1f} WPM")
        st.progress(min(latest["backspace_count"] / 20, 1.0), text=f"Backspaces — {int(latest['backspace_count'])}")
        st.progress(min(latest["average_pause"], 1.0), text=f"Average Pause — {latest['average_pause']:.3f}s")
        st.progress(min(latest["average_key_hold"] * 4, 1.0), text=f"Key Hold — {latest['average_key_hold']:.3f}s")
        st.progress(min(latest["keyboard_idle_ratio"], 1.0), text=f"Idle Ratio — {latest['keyboard_idle_ratio']:.2f}")

    with right:
        st.markdown("<div class='section-title'><span class='idx'>⊙</span>Mouse Behaviour</div>", unsafe_allow_html=True)
        st.progress(min(latest["mouse_speed"] / 800, 1.0), text=f"Mouse Speed — {latest['mouse_speed']:.1f}")
        st.progress(min(latest["click_count"] / 100, 1.0), text=f"Clicks — {int(latest['click_count'])}")
        st.progress(min(latest["scroll_velocity"] / 250, 1.0), text=f"Scroll Velocity — {latest['scroll_velocity']:.1f}")
        st.progress(min(latest["movement_entropy"], 1.0), text=f"Movement Entropy — {latest['movement_entropy']:.2f}")
        st.progress(min(latest["mouse_idle_ratio"], 1.0), text=f"Idle Mouse Ratio — {latest['mouse_idle_ratio']:.2f}")

# ---------- NLP ----------
if active_section == "NLP Analysis":
    st.markdown("<div class='section-title'><span class='idx'>✎</span>Writing Style Analysis</div>", unsafe_allow_html=True)

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Sentiment", latest["sentiment_label"])
    n2.metric("Sentiment Score", latest["sentiment_score"])
    n3.metric("Word Count", int(latest["word_count"]))
    n4.metric("Lexical Diversity", latest["lexical_diversity"])

    st.markdown("<br>", unsafe_allow_html=True)
    caps = px.bar(
        x=["Caps Ratio", "Exclamation", "Question Marks"],
        y=[latest["caps_ratio"], latest["exclamation_count"], latest["question_count"]],
        color=["Caps Ratio", "Exclamation", "Question Marks"],
        color_discrete_sequence=[TEAL, BLUE, GOLD]
    )
    caps.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
    theme(caps, height=340)
    st.plotly_chart(caps, width="stretch")

# ---------- MODEL INSIGHTS ----------
if active_section == "Explainable AI":
    st.markdown("<div class='section-title'><span class='idx'>▣</span>MindTraceNet Feature Importance</div>", unsafe_allow_html=True)
    if importance.empty:
        st.info("Feature importance becomes available after the model training step.")
    else:
        top = importance.head(10)
        feat = px.bar(
            top, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale=[PANEL_2, TEAL, GOLD]
        )
        feat.update_layout(height=460, yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        theme(feat)
        st.plotly_chart(feat, width="stretch")
        explanation_data = pd.DataFrame({
            "Feature": ["Late-night activity", "Social distraction", "Keyboard idle", "Mouse idle", "Writing sentiment"],
            "Contribution": [
                float(latest.get("late_night_ratio", 0)),
                float(latest.get("social_media_ratio", 0)),
                float(latest.get("keyboard_idle_ratio", 0)) * 100,
                float(latest.get("mouse_idle_ratio", 0)) * 100,
                float(latest.get("sentiment_score", 0)) * 10,
            ]
        }).sort_values("Contribution", ascending=True)
        contribution = px.bar(explanation_data, x="Contribution", y="Feature", orientation="h", color="Contribution", color_continuous_scale=[BLUE, TEAL, GOLD])
        contribution.update_layout(title="Current contributing signals", coloraxis_showscale=False)
        theme(contribution, height=320)
        st.plotly_chart(contribution, width="stretch")
        st.info("The strongest signals currently influencing the reading are shown above. These are behavioural indicators, not a medical diagnosis.")

# ---------- HISTORY ----------
if active_section == "Reports":
    st.markdown("<div class='section-title'><span class='idx'>⟲</span>Stress History Timeline</div>", unsafe_allow_html=True)
    history = live_history.copy()
    history["Timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
    history["Focus Score"] = pd.to_numeric(history["focus_score"], errors="coerce")
    trend = history[["Timestamp", "burnout_risk_index", "stress_probability", "Focus Score"]].rename(columns={
        "burnout_risk_index": "Burnout Risk", "stress_probability": "Stress Probability"
    }).melt(id_vars="Timestamp", var_name="Reading", value_name="Score")
    line = px.line(trend, x="Timestamp", y="Score", color="Reading", markers=True,
                   color_discrete_map={"Burnout Risk": RED, "Stress Probability": GOLD, "Focus Score": BLUE})
    line.update_yaxes(range=[0, 100], title="Score")
    line.update_xaxes(title="Session time")
    theme(line, height=380)
    st.plotly_chart(line, width="stretch")
    st.markdown("### Live prediction accuracy")
    evaluated_live = live_accuracy_data()
    if evaluated_live.empty:
        st.info("No live accuracy graph is available yet. Label a prediction with an independent stress level using evaluate_realtime.py, then refresh this page.")
    else:
        accuracy_value = evaluated_live["Correct"].mean() * 100
        accuracy_col, samples_col = st.columns(2)
        accuracy_col.metric("Live accuracy", f"{accuracy_value:.1f}%")
        samples_col.metric("Labeled predictions", len(evaluated_live))

        accuracy_fig = px.line(
            evaluated_live,
            x="Sample",
            y="Cumulative accuracy",
            markers=True,
            title="Cumulative accuracy on labeled live data",
        )
        accuracy_fig.update_yaxes(range=[0, 100], title="Accuracy (%)")
        accuracy_fig.update_xaxes(title="Labeled prediction")
        accuracy_fig.update_traces(line_color=TEAL, marker=dict(size=8))
        theme(accuracy_fig, height=300)
        st.plotly_chart(accuracy_fig, width="stretch")

        confusion = pd.crosstab(
            evaluated_live["Actual"],
            evaluated_live["Predicted"],
            dropna=False,
        ).reindex(index=["High", "Moderate", "Low"], columns=["High", "Moderate", "Low"], fill_value=0)
        confusion_fig = px.imshow(
            confusion,
            text_auto=True,
            color_continuous_scale=[[0, PANEL], [1, TEAL]],
            title="Live-data confusion matrix",
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        )
        theme(confusion_fig, height=320)
        st.plotly_chart(confusion_fig, width="stretch")
    report_text = wellness_report_text()
    report_csv = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"), "session_id": latest["session_id"],
        "stress_level": stress, "stress_probability": confidence, "burnout_risk_index": burnout,
        "focus_score": focus_score, "distraction_score": compute_distraction(latest),
        "typing_speed": latest["typing_speed"], "mouse_speed": latest["mouse_speed"],
        "sentiment_label": latest["sentiment_label"], "sentiment_score": latest["sentiment_score"],
    }])
    REPORTS_DIR.mkdir(exist_ok=True)
    report_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if st.button("Save report to history", type="primary"):
        (REPORTS_DIR / f"mindtrace_report_{report_stamp}.txt").write_text(report_text, encoding="utf-8")
        st.success("Report saved to the local reports folder.")
    export_left, export_right = st.columns(2)
    with export_left:
        st.download_button("Download wellness CSV", report_csv.to_csv(index=False), file_name="mindtrace_wellness_report.csv", mime="text/csv")
    with export_right:
        pdf_bytes = wellness_pdf()
        if pdf_bytes:
            st.download_button(
                "Download PDF report",
                pdf_bytes,
                file_name=f"mindtrace_wellness_report_{report_stamp}.pdf",
                mime="application/pdf",
                key="download_wellness_pdf",
            )
        else:
            st.info("Install reportlab to enable PDF export.")
    saved_reports = sorted(REPORTS_DIR.glob("mindtrace_report_*.txt"), reverse=True)
    if saved_reports:
        st.markdown("### Saved reports")
        for saved_report in saved_reports[:10]:
            st.download_button(saved_report.name, saved_report.read_text(encoding="utf-8"), file_name=saved_report.name, key=f"download_{saved_report.name}")

# ---------- WELLNESS CENTER ----------
if active_section == "Wellness Center":
    st.markdown("<div class='section-title'><span class='idx'>✦</span>Wellness Center</div>", unsafe_allow_html=True)
    wellness_left, wellness_right = st.columns(2)
    with wellness_left:
        st.markdown("### Guided breathing")
        st.caption("A simple 4-4-4-4 breathing cycle to help lower cognitive load.")
        breathing_phase = st.selectbox("Breathing phase", ["Inhale", "Hold", "Exhale", "Rest"], label_visibility="collapsed")
        st.progress({"Inhale": 0.9, "Hold": 0.65, "Exhale": 0.25, "Rest": 0.05}[breathing_phase], text=breathing_phase)
        if st.button("Start 60-second breathing session", type="primary"):
            st.session_state.breathing_started = time.time()
            st.success("Breathing session started. Follow the phase indicator.")
    with wellness_right:
        st.markdown("### Daily check-in")
        mood = st.select_slider("How are you feeling?", ["Stressed", "Low", "Neutral", "Good", "Great"], value="Neutral")
        if st.button("Save mood check-in"):
            mood_path = DATA_DIR / "mood_checkins.csv"
            mood_row = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "mood": mood, "stress_probability": confidence}])
            existing = pd.read_csv(mood_path) if mood_path.exists() else pd.DataFrame()
            pd.concat([existing, mood_row], ignore_index=True).to_csv(mood_path, index=False)
            st.success("Mood check-in saved privately on this device.")
    if burnout >= 60 or confidence >= 60:
        st.warning("Your current readings suggest taking a short break and trying guided breathing.")
    if burnout >= 70:
        st.error("High burnout signal detected. Consider stopping for a longer recovery break.")
    if float(latest["social_media_ratio"]) > float(latest["productivity_ratio"]):
        st.info("Distraction is currently above productive browsing. A short focus block may help.")
    if float(latest["late_night_ratio"]) > 20:
        st.info("Late-night activity is elevated. Protect your wind-down and sleep routine tonight.")
    recommendations = []
    if burnout >= 70 or confidence >= 70:
        recommendations.append("Your stress reading is elevated. Take a 20-minute break before starting another focused block.")
    if float(latest["social_media_ratio"]) + float(latest["entertainment_ratio"]) > float(latest["productivity_ratio"]):
        recommendations.append("Distraction is currently competing with productive activity. Try a short focus timer.")
    if float(latest["typing_speed"]) < 45:
        recommendations.append("Typing speed is lower than the usual fatigue threshold. Slow down and reset your posture.")
    if str(latest["sentiment_label"]) == "NEGATIVE":
        recommendations.append("Your writing sentiment is negative. A brief pause or supportive conversation may help.")
    if not recommendations:
        recommendations.append("Your current signals look balanced. Keep your next break scheduled and maintain the rhythm.")
    st.markdown("### Personal suggestions")
    for recommendation in recommendations[:5]:
        st.markdown(f"<div class='recommend'>{recommendation}</div>", unsafe_allow_html=True)
    mood_path = DATA_DIR / "mood_checkins.csv"
    if mood_path.exists():
        mood_history = pd.read_csv(mood_path)
        if not mood_history.empty:
            st.markdown("### Mood and stress history")
            mood_history["timestamp"] = pd.to_datetime(mood_history["timestamp"], errors="coerce")
            mood_chart = px.line(mood_history, x="timestamp", y="stress_probability", markers=True)
            mood_chart.update_traces(line=dict(color=GOLD, width=2.5))
            mood_chart.update_yaxes(range=[0, 100], title="Stress probability")
            theme(mood_chart, height=280)
            st.plotly_chart(mood_chart, width="stretch")

    st.markdown("<div class='companion-panel'><h3>🧠 MindTrace Wellness Companion</h3><span>Talk to your AI wellness companion about your day.</span></div>", unsafe_allow_html=True)
    st.caption("Talk about your day and receive reflective, metric-aware support. This is not medical advice or a diagnosis.")
    if "companion_messages" not in st.session_state:
        st.session_state.companion_messages = [{
            "role": "assistant",
            "content": "Hi, I’m your MindTrace Wellness Companion. What has your day felt like so far?",
            "timestamp": datetime.now().strftime("%H:%M"),
        }]

    companion_metrics = {
        "stress_level": stress,
        "stress_probability": confidence,
        "burnout": burnout,
        "focus": focus_score,
        "distraction": compute_distraction(latest),
        "keyboard_idle": float(latest.get("keyboard_idle_ratio", 0)),
        "late_night": float(latest.get("late_night_ratio", 0)),
    }

    companion_left, companion_right = st.columns([1.15, 0.85])
    with companion_left:
        for message in st.session_state.companion_messages:
            with st.chat_message(message["role"]):
                st.caption(message["timestamp"])
                st.markdown(message["content"])
        journal = st.text_area(
            "How was your day today?",
            placeholder="Tell MindTrace how you’re feeling, what happened, or what’s stressing you.",
            height=150,
            key="companion_journal",
        )
        if st.button("Share with MindTrace", type="primary", key="companion_submit") and journal.strip():
            emotions, emotional_confidence, safety_flag = analyze_journal(journal)
            if analyze_journal_metrics:
                analyze_journal_metrics(journal)
            response = companion_response(journal, companion_metrics, emotions, safety_flag)
            now_text = datetime.now().strftime("%H:%M")
            st.session_state.companion_messages.extend([
                {"role": "user", "content": journal.strip(), "timestamp": now_text},
                {"role": "assistant", "content": response, "timestamp": now_text},
            ])
            mood_history_path = DATA_DIR / "mood_history.csv"
            mood_record = pd.DataFrame([{
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "journal_entry": journal.strip(),
                "detected_emotion": ", ".join(emotions),
                "sentiment_score": journal_sentiment(journal),
                "stress_level": stress,
                "burnout_risk_index": burnout,
                "focus_score": focus_score,
                "emotional_confidence": emotional_confidence,
            }])
            existing_mood_history = pd.read_csv(mood_history_path) if mood_history_path.exists() else pd.DataFrame()
            pd.concat([existing_mood_history, mood_record], ignore_index=True).to_csv(mood_history_path, index=False)
            st.rerun()

    with companion_right:
        last_user = next((item for item in reversed(st.session_state.companion_messages) if item["role"] == "user"), None)
        if last_user:
            detected_emotions, emotional_confidence, _ = analyze_journal(last_user["content"])
        else:
            detected_emotions, emotional_confidence = ["Waiting for journal"], 0.0
        st.markdown("**Possible emotions detected from today’s journal**")
        st.markdown(" ".join(f"`{emotion}`" for emotion in detected_emotions))
        st.progress(emotional_confidence, text=f"Emotional confidence · {emotional_confidence:.0%}")
        st.markdown(f"""
        <div class='card'>
            <div class='kpi-label'>Daily Reflection</div>
            <div style='color:{TEXT_HI}; line-height:1.8;'>
                <b>Today's mood:</b> {detected_emotions[0]}<br>
                <b>Stress trigger signal:</b> {stress}<br>
                <b>Burnout risk:</b> {burnout:.1f}/100<br>
                <b>Focus score:</b> {focus_score:.1f}%<br>
                <b>Positive habit:</b> Your activity was captured privately on this device.<br>
                <b>Tomorrow's focus:</b> Take one intentional break before your next long work block.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("Three Good Things Today"):
        good_one = st.text_input("Good thing #1", key="good_thing_1")
        good_two = st.text_input("Good thing #2", key="good_thing_2")
        good_three = st.text_input("Good thing #3", key="good_thing_3")
        if st.button("Save gratitude", key="save_gratitude"):
            gratitude = " | ".join(item for item in [good_one, good_two, good_three] if item.strip())
            if gratitude:
                mood_history_path = DATA_DIR / "mood_history.csv"
                gratitude_record = pd.DataFrame([{
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "journal_entry": f"Gratitude: {gratitude}",
                    "detected_emotion": "Grateful",
                    "sentiment_score": 1.0,
                    "stress_level": stress,
                    "burnout_risk_index": burnout,
                    "focus_score": focus_score,
                    "emotional_confidence": 0.75,
                }])
                existing_mood_history = pd.read_csv(mood_history_path) if mood_history_path.exists() else pd.DataFrame()
                pd.concat([existing_mood_history, gratitude_record], ignore_index=True).to_csv(mood_history_path, index=False)
                st.success("Your gratitude reflection was saved privately.")

    with st.expander("Guided reflection prompts"):
        st.write("What challenged you today? · What made you smile? · What are you grateful for? · How energized do you feel from 1–10?")

    with st.expander("Stress relief toolkit"):
        tool = st.radio("Choose a tool", ["Breathing", "Pomodoro", "Hydration", "Meditation", "Eye reset", "Focus music"], horizontal=True, key="wellness_tool")
        if tool == "Breathing":
            phase = int(time.time() // 4) % 4
            phase_labels = ["Inhale", "Hold", "Exhale", "Rest"]
            st.markdown(f"### {phase_labels[phase]}")
            st.progress((time.time() % 4) / 4, text=f"{4 - int(time.time() % 4)} seconds")
            st.caption("Repeat the four phases for a calm 4-4-4-4 cycle.")
        elif tool == "Pomodoro":
            st.number_input("Focus minutes", min_value=5, max_value=60, value=25, step=5, key="pomodoro_minutes")
            if st.button("Start focus block", key="start_pomodoro"):
                st.session_state.pomodoro_started = datetime.now().isoformat(timespec="seconds")
                st.success("Focus block started. Your next planned break is important.")
        elif tool == "Hydration":
            water = st.number_input("Glasses today", min_value=0, max_value=20, value=0, step=1, key="water_glasses")
            st.progress(min(water / 8, 1.0), text=f"{water}/8 glasses")
        elif tool == "Meditation":
            meditation_minutes = st.slider("Meditation length", 1, 20, 5, key="meditation_minutes")
            st.caption(f"Set aside {meditation_minutes} quiet minutes. Keep attention on your breathing.")
        elif tool == "Eye reset":
            st.markdown("### 20-20-20 reset")
            st.caption("Every 20 minutes, look at something 20 feet away for 20 seconds.")
            if st.button("Mark eye break complete", key="eye_break"):
                st.success("Eye break recorded for this session.")
        else:
            st.caption("No local audio assets are bundled yet. Add MP3 files under assets/audio to enable playback.")

    mood_history_path = DATA_DIR / "mood_history.csv"
    if mood_history_path.exists():
        companion_history = pd.read_csv(mood_history_path)
        if not companion_history.empty:
            st.markdown("### Companion mood timeline")
            companion_history["timestamp"] = pd.to_datetime(companion_history["timestamp"], errors="coerce")
            mood_timeline = px.scatter(companion_history, x="timestamp", y="burnout_risk_index", color="detected_emotion", hover_data=["journal_entry"])
            mood_timeline.update_yaxes(range=[0, 100], title="Burnout risk")
            mood_timeline.update_xaxes(title="Reflection time")
            theme(mood_timeline, height=320)
            st.plotly_chart(mood_timeline, width="stretch")

# ---------- SETTINGS ----------
if active_section == "Settings":
    st.markdown("<div class='section-title'><span class='idx'>⚙</span>Settings</div>", unsafe_allow_html=True)
    st.toggle("Auto-refresh live readings", value=True, key="settings_refresh")
    st.select_slider("Refresh interval", [5, 10, 30, 60], value=10, key="settings_interval")
    st.info("Mindtrace reads local tracker files and keeps your behavioural data on this device.")

st.markdown("<br>", unsafe_allow_html=True)
st.divider()
st.caption(f"Mindtrace · Updated {datetime.now().strftime('%d %B %Y, %I:%M %p')}")