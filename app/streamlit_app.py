"""
streamlit_app.py — Football Player Market Value & Fitness Predictor

A live, interactive web app that lets scouts, analysts and fans
estimate what a football player is worth and how physically capable they are.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Push to GitHub → connect to Streamlit Cloud
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import (
    MODEL_FILE, FEATURE_LIST_FILE, PROCESSED_DATA_FILE,
    POSITION_GROUPS, LEAGUE_PRESTIGE, DEFAULT_LEAGUE_PRESTIGE,
    FITNESS_WEIGHTS, ATTACKING_WEIGHTS, PRIME_AGE_RANGES,
    LOG_TARGET,
)
from src.feature_engineering import (
    get_position_group, _prime_age_score_single,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚽ FootballIQ — Player Value Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: #0f1117; color: #e8eaed; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252836);
        border: 1px solid #3a3f55;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px 0;
    }
    .metric-card .label {
        font-size: 13px;
        color: #8b9aba;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .metric-card .value {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-card .sub {
        font-size: 12px;
        color: #636e8a;
        margin-top: 4px;
    }

    /* Value prediction hero */
    .value-hero {
        background: linear-gradient(135deg, #1a472a, #2d6a4f);
        border: 2px solid #52b788;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        margin: 15px 0;
    }
    .value-hero .currency { font-size: 20px; color: #95d5b2; }
    .value-hero .amount { font-size: 52px; font-weight: 800; color: #ffffff; }
    .value-hero .band { font-size: 14px; color: #b7e4c7; margin-top: 8px; }

    /* Fitness badge */
    .fitness-excellent { color: #52b788; font-weight: bold; }
    .fitness-good { color: #74c69d; font-weight: bold; }
    .fitness-average { color: #f4a261; font-weight: bold; }
    .fitness-poor { color: #e76f51; font-weight: bold; }

    /* Section headers */
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #a8b4cf;
        border-bottom: 1px solid #2d3148;
        padding-bottom: 8px;
        margin: 20px 0 14px 0;
    }

    /* Sidebar */
    .css-1d391kg { background: #161824; }

    /* Warning box */
    .warning-box {
        background: #2a1f1f;
        border: 1px solid #7c3d3d;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        font-size: 14px;
        color: #f4a261;
    }

    /* Info box */
    .info-box {
        background: #1a2035;
        border: 1px solid #2d4a7a;
        border-radius: 8px;
        padding: 12px 15px;
        margin: 10px 0;
        font-size: 13px;
        color: #7eb5f5;
    }

    /* Position pill */
    .pos-pill {
        display: inline-block;
        background: #2d4a7a;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 12px;
        color: #7eb5f5;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL & DATA LOADING  (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading prediction model...")
def load_model():
    """Load the trained XGBoost pipeline and feature list."""
    import joblib
    model = joblib.load(MODEL_FILE)
    features = joblib.load(FEATURE_LIST_FILE)
    return model, features


@st.cache_data(show_spinner="Loading player database...")
def load_player_db():
    """Load processed player data for comparables lookup."""
    if not os.path.exists(PROCESSED_DATA_FILE):
        return None
    df = pd.read_csv(PROCESSED_DATA_FILE)
    return df


def model_available() -> bool:
    return os.path.exists(MODEL_FILE) and os.path.exists(FEATURE_LIST_FILE)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE COMPUTATION  (replicates feature_engineering.py logic for single row)
# ─────────────────────────────────────────────────────────────────────────────

def compute_engineered_features(inputs: dict) -> dict:
    """Compute all engineered features from raw user inputs."""
    pos_str = inputs.get("player_positions", "ST")
    pos_group = get_position_group(pos_str)
    age = inputs.get("age", 25)

    # 1. Prime age score
    prime_age_score = _prime_age_score_single(age, pos_group)

    # 2. Potential gap
    potential_gap = max(0, inputs.get("potential", 75) - inputs.get("overall", 70))

    # 3. Fitness composite
    fitness_composite = sum(
        inputs.get(col, 65) * w for col, w in FITNESS_WEIGHTS.items()
    )
    total_w = sum(FITNESS_WEIGHTS.values())
    fitness_composite = fitness_composite / total_w

    # 4. Attacking output score
    attacking_output_score = sum(
        inputs.get(col, 60) * w for col, w in ATTACKING_WEIGHTS.items()
    )
    total_aw = sum(ATTACKING_WEIGHTS.values())
    attacking_output_score = attacking_output_score / total_aw

    # 5. League prestige score
    league_prestige_score = LEAGUE_PRESTIGE.get(
        inputs.get("league_name", ""), DEFAULT_LEAGUE_PRESTIGE
    )

    # 6. Versatility score
    pos_str_raw = inputs.get("player_positions", "ST")
    versatility_score = len(pos_str_raw.split(",")) if pos_str_raw else 1

    # 7. Physical index (simplified; not dataset-normalised in app)
    height = inputs.get("height_cm", 180) or 180
    weight = inputs.get("weight_kg", 75) or 75
    strength = inputs.get("power_strength", 70)
    physic = inputs.get("physic", 70)
    raw_index = (strength * physic) / (weight / height)
    physical_index = min(100, max(0, (raw_index - 400) / 20))  # Approximate normalisation

    # Categorical encodings
    preferred_foot_enc = 1 if inputs.get("preferred_foot", "Right") == "Right" else 0
    pos_map = {"GK": 0, "CB": 1, "FB": 2, "CM": 3, "WM": 4, "FW": 5}
    position_group_enc = pos_map.get(pos_group, 5)

    return {
        "prime_age_score": prime_age_score,
        "potential_gap": potential_gap,
        "fitness_composite": fitness_composite,
        "attacking_output_score": attacking_output_score,
        "league_prestige_score": league_prestige_score,
        "versatility_score": versatility_score,
        "physical_index": physical_index,
        "preferred_foot_enc": preferred_foot_enc,
        "position_group_enc": position_group_enc,
    }


def build_feature_row(inputs: dict, feature_list: list) -> pd.DataFrame:
    """Build a single-row DataFrame with all model features."""
    eng = compute_engineered_features(inputs)
    all_values = {**inputs, **eng}
    row = {f: all_values.get(f, 0) for f in feature_list}
    return pd.DataFrame([row])


def predict(model, feature_list, inputs: dict) -> dict:
    """Run prediction and return value + confidence band."""
    X = build_feature_row(inputs, feature_list)
    log_pred = model.predict(X)[0]
    value = np.expm1(log_pred)

    rmse_approx = 0.40
    low = np.expm1(log_pred - rmse_approx)
    high = np.expm1(log_pred + rmse_approx)

    return {
        "value": value,
        "low": low,
        "high": high,
        "log_pred": log_pred,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def fitness_gauge(score: float) -> go.Figure:
    """Circular gauge for fitness composite score."""
    if score >= 80:
        color, label = "#52b788", "Excellent"
    elif score >= 65:
        color, label = "#74c69d", "Good"
    elif score >= 50:
        color, label = "#f4a261", "Average"
    else:
        color, label = "#e76f51", "Poor"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score, 1),
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"Fitness Score<br><span style='font-size:14px;color:{color}'>{label}</span>",
               "font": {"color": "#a8b4cf", "size": 16}},
        number={"font": {"color": "#ffffff", "size": 38}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#636e8a", "tickfont": {"color": "#636e8a"}},
            "bar": {"color": color},
            "bgcolor": "#1e2130",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#1a1f2e"},
                {"range": [50, 65], "color": "#1f2535"},
                {"range": [65, 80], "color": "#202840"},
                {"range": [80, 100], "color": "#1f3040"},
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 2},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20),
        height=220,
    )
    return fig


def radar_chart(inputs: dict) -> go.Figure:
    """Radar chart of the six FIFA attribute categories."""
    categories = ["Pace", "Shooting", "Passing", "Dribbling", "Defending", "Physical"]
    keys = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
    values = [inputs.get(k, 50) for k in keys]
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(82, 183, 136, 0.2)",
        line=dict(color="#52b788", width=2),
        name="Player Attributes",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont=dict(color="#636e8a"),
                            gridcolor="#2d3148"),
            angularaxis=dict(tickfont=dict(color="#a8b4cf"),
                             gridcolor="#2d3148"),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=40, r=40, t=30, b=30),
        height=280,
    )
    return fig


def age_curve_chart(age: int, pos_group: str) -> go.Figure:
    """Show the prime age curve for the player's position with their age marked."""
    ages = list(range(15, 42))
    scores = [_prime_age_score_single(a, pos_group) for a in ages]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ages, y=scores,
        mode="lines",
        line=dict(color="#52b788", width=3),
        fill="tozeroy",
        fillcolor="rgba(82, 183, 136, 0.1)",
        name="Prime Score",
    ))
    fig.add_vline(
        x=age, line_dash="dash", line_color="#f4a261",
        annotation_text=f" Age {age}",
        annotation_font_color="#f4a261",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Age", gridcolor="#2d3148", color="#636e8a"),
        yaxis=dict(title="Prime Score", range=[0, 1.1],
                   gridcolor="#2d3148", color="#636e8a"),
        margin=dict(l=10, r=10, t=20, b=30),
        height=200,
        showlegend=False,
    )
    return fig


def comparables_chart(player_db: pd.DataFrame, predicted_value: float,
                      pos_group: str, overall: int) -> go.Figure:
    """Scatter of similar players: overall vs. value, with prediction marked."""
    if player_db is None or len(player_db) == 0:
        return None

    if "position_group" not in player_db.columns:
        return None

    similar = player_db[
        (player_db["position_group"] == pos_group) &
        (player_db["overall"].between(overall - 5, overall + 5)) &
        (player_db["value_eur"] > 0)
    ].copy()

    if len(similar) < 5:
        similar = player_db[
            (player_db["overall"].between(overall - 7, overall + 7)) &
            (player_db["value_eur"] > 0)
        ].copy()

    sample = similar.sample(min(200, len(similar)), random_state=42)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sample["overall"],
        y=sample["value_eur"] / 1_000_000,
        mode="markers",
        marker=dict(color="#2d4a7a", size=6, opacity=0.6),
        text=sample.get("short_name", sample.index),
        hovertemplate="<b>%{text}</b><br>Overall: %{x}<br>Value: €%{y:.1f}M<extra></extra>",
        name="Similar Players",
    ))
    fig.add_trace(go.Scatter(
        x=[overall],
        y=[predicted_value / 1_000_000],
        mode="markers",
        marker=dict(color="#f4a261", size=16, symbol="star"),
        name="Your Player",
        hovertemplate=f"<b>Your Player</b><br>Overall: {overall}<br>Value: €{predicted_value/1e6:.1f}M<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Overall Rating", gridcolor="#2d3148", color="#636e8a"),
        yaxis=dict(title="Market Value (€M)", gridcolor="#2d3148", color="#636e8a"),
        legend=dict(font=dict(color="#a8b4cf")),
        margin=dict(l=10, r=10, t=20, b=30),
        height=300,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    """Render the sidebar input form and return the input dictionary."""
    st.sidebar.markdown("## ⚽ Player Profile")
    st.sidebar.markdown("---")

    # ── Identity ──────────────────────────────────────────────────────────
    st.sidebar.markdown("**🧍 Identity**")

    position = st.sidebar.selectbox(
        "Primary Position",
        options=["ST", "CF", "LW", "RW", "CAM", "CM", "CDM", "LM", "RM",
                 "LB", "RB", "LWB", "RWB", "CB", "GK"],
        index=0,
    )

    age = st.sidebar.slider("Age", 16, 42, 24)
    overall = st.sidebar.slider("Overall Rating", 40, 99, 72)
    potential = st.sidebar.slider("Potential Rating", overall, 99, min(overall + 8, 99))
    preferred_foot = st.sidebar.selectbox("Preferred Foot", ["Right", "Left"], index=0)
    weak_foot = st.sidebar.slider("Weak Foot ★", 1, 5, 3)
    skill_moves = st.sidebar.slider("Skill Moves ★", 1, 5, 3)

    st.sidebar.markdown("---")

    # ── Physical & Fitness ────────────────────────────────────────────────
    st.sidebar.markdown("**💪 Physical & Fitness**")
    height_cm = st.sidebar.slider("Height (cm)", 155, 205, 181)
    weight_kg = st.sidebar.slider("Weight (kg)", 55, 105, 75)

    is_gk = position == "GK"
    col_a, col_b = st.sidebar.columns(2)

    pace = col_a.slider("Pace", 20, 99, 72 if not is_gk else 45)
    shooting = col_b.slider("Shooting", 20, 99, 68 if not is_gk else 20)
    passing = col_a.slider("Passing", 20, 99, 65)
    dribbling = col_b.slider("Dribbling", 20, 99, 68 if not is_gk else 30)
    defending = col_a.slider("Defending", 20, 99, 40 if not is_gk else 30)
    physic = col_b.slider("Physical", 20, 99, 65)

    st.sidebar.markdown("---")

    # ── Detailed Physical ─────────────────────────────────────────────────
    st.sidebar.markdown("**🏃 Detailed Physical**")
    stamina = st.sidebar.slider("Stamina", 20, 99, 70)
    strength = st.sidebar.slider("Strength", 20, 99, 65)
    acceleration = st.sidebar.slider("Acceleration", 20, 99, 73)
    sprint_speed = st.sidebar.slider("Sprint Speed", 20, 99, 71)
    agility = st.sidebar.slider("Agility", 20, 99, 68)
    reactions = st.sidebar.slider("Reactions", 20, 99, 72)
    jumping = st.sidebar.slider("Jumping", 20, 99, 65)
    balance = st.sidebar.slider("Balance", 20, 99, 65)

    st.sidebar.markdown("---")

    # ── Technical ─────────────────────────────────────────────────────────
    st.sidebar.markdown("**🎯 Technical**")
    finishing = st.sidebar.slider("Finishing", 20, 99, 65 if not is_gk else 15)
    short_passing = st.sidebar.slider("Short Passing", 20, 99, 68)
    dribbling_skill = st.sidebar.slider("Dribbling (Skill)", 20, 99, 65 if not is_gk else 25)
    crossing = st.sidebar.slider("Crossing", 20, 99, 60)
    shot_power = st.sidebar.slider("Shot Power", 20, 99, 65 if not is_gk else 20)
    long_passing = st.sidebar.slider("Long Passing", 20, 99, 62)
    ball_control = st.sidebar.slider("Ball Control", 20, 99, 68 if not is_gk else 30)

    st.sidebar.markdown("---")

    # ── GK Attributes (only relevant if GK) ───────────────────────────────
    gk_diving = gk_handling = gk_reflexes = gk_positioning = gk_kicking = gk_speed = 0
    if is_gk:
        st.sidebar.markdown("**🧤 Goalkeeper**")
        gk_diving = st.sidebar.slider("GK Diving", 20, 99, 75)
        gk_handling = st.sidebar.slider("GK Handling", 20, 99, 74)
        gk_reflexes = st.sidebar.slider("GK Reflexes", 20, 99, 78)
        gk_positioning = st.sidebar.slider("GK Positioning", 20, 99, 73)
        gk_kicking = st.sidebar.slider("GK Kicking", 20, 99, 65)
        gk_speed = st.sidebar.slider("GK Speed", 20, 99, 55)
        st.sidebar.markdown("---")

    # ── Club & League ─────────────────────────────────────────────────────
    st.sidebar.markdown("**🏟️ Club & League**")
    league = st.sidebar.selectbox(
        "League",
        options=sorted(LEAGUE_PRESTIGE.keys()),
        index=sorted(LEAGUE_PRESTIGE.keys()).index("English Premier League"),
    )

    mentality_vision = st.sidebar.slider("Vision", 20, 99, 65)
    mentality_positioning = st.sidebar.slider("Positioning", 20, 99, 68)
    mentality_aggression = st.sidebar.slider("Aggression", 20, 99, 62)
    mentality_interceptions = st.sidebar.slider("Interceptions", 20, 99, 50 if not is_gk else 20)
    mentality_penalties = st.sidebar.slider("Penalties", 20, 99, 60)

    defending_standing = st.sidebar.slider("Standing Tackle", 20, 99, 45 if not is_gk else 20)
    defending_sliding = st.sidebar.slider("Sliding Tackle", 20, 99, 40 if not is_gk else 20)
    defending_marking = st.sidebar.slider("Marking", 20, 99, 42 if not is_gk else 20)

    # ── Assemble dict ─────────────────────────────────────────────────────
    return {
        "player_positions": position,
        "age": age,
        "overall": overall,
        "potential": potential,
        "preferred_foot": preferred_foot,
        "weak_foot": weak_foot,
        "skill_moves": skill_moves,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "pace": pace,
        "shooting": shooting,
        "passing": passing,
        "dribbling": dribbling,
        "defending": defending,
        "physic": physic,
        "power_stamina": stamina,
        "power_strength": strength,
        "movement_acceleration": acceleration,
        "movement_sprint_speed": sprint_speed,
        "movement_agility": agility,
        "movement_reactions": reactions,
        "power_jumping": jumping,
        "movement_balance": balance,
        "attacking_finishing": finishing,
        "attacking_short_passing": short_passing,
        "skill_dribbling": dribbling_skill,
        "attacking_crossing": crossing,
        "power_shot_power": shot_power,
        "skill_long_passing": long_passing,
        "skill_ball_control": ball_control,
        "mentality_vision": mentality_vision,
        "mentality_positioning": mentality_positioning,
        "mentality_aggression": mentality_aggression,
        "mentality_interceptions": mentality_interceptions,
        "mentality_penalties": mentality_penalties,
        "defending_standing_tackle": defending_standing,
        "defending_sliding_tackle": defending_sliding,
        "defending_marking_awareness": defending_marking,
        "goalkeeping_diving": gk_diving,
        "goalkeeping_handling": gk_handling,
        "goalkeeping_reflexes": gk_reflexes,
        "goalkeeping_positioning": gk_positioning,
        "goalkeeping_kicking": gk_kicking,
        "goalkeeping_speed": gk_speed,
        "league_name": league,
        # Remaining attributes default from FIFA averages
        "movement_reactions": reactions,
        "power_long_shots": shot_power - 5,
        "attacking_heading_accuracy": 60,
        "attacking_volleys": 55,
        "skill_curve": 60,
        "skill_fk_accuracy": 55,
        "mentality_aggression": mentality_aggression,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FORMAT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def format_value(v: float) -> str:
    if v >= 1_000_000:
        return f"€{v/1_000_000:.1f}M"
    elif v >= 1_000:
        return f"€{v/1_000:.0f}K"
    return f"€{v:.0f}"


def fitness_label(score: float) -> str:
    if score >= 80:
        return "🟢 Excellent"
    elif score >= 65:
        return "🟡 Good"
    elif score >= 50:
        return "🟠 Average"
    return "🔴 Poor"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
        <div style='text-align:center; padding: 20px 0 10px 0;'>
            <h1 style='font-size:38px; font-weight:800; color:#ffffff; margin:0;'>
                ⚽ FootballIQ
            </h1>
            <p style='font-size:17px; color:#7eb5f5; margin:6px 0 0 0;'>
                AI-Powered Football Player Market Value & Fitness Predictor
            </p>
            <p style='font-size:13px; color:#636e8a; margin:4px 0 0 0;'>
                Powered by XGBoost · Trained on 100,000+ player-seasons (FIFA 15–23)
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Model check ──────────────────────────────────────────────────────────
    if not model_available():
        st.markdown("""
        <div class='warning-box'>
            ⚠️  <strong>Model not found.</strong>  Please run the training notebooks first:<br><br>
            <code>jupyter notebook notebooks/01_eda_and_cleaning.py</code><br>
            <code>jupyter notebook notebooks/02_feature_engineering.py</code><br>
            <code>jupyter notebook notebooks/03_model_training.py</code><br><br>
            This will generate <code>models/best_model.pkl</code> and <code>models/feature_list.pkl</code>.
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "📥 **Data**: Download `male_players_legacy.csv` from "
            "[Kaggle — stefanoleone992/fifa-23-complete-player-dataset]"
            "(https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset) "
            "and place it in `data/raw/`."
        )
        st.stop()

    model, feature_list = load_model()
    player_db = load_player_db()

    # ── Sidebar inputs ────────────────────────────────────────────────────────
    inputs = render_sidebar()
    eng = compute_engineered_features(inputs)

    # ── Prediction ────────────────────────────────────────────────────────────
    all_inputs = {**inputs, **eng}
    result = predict(model, feature_list, all_inputs)
    predicted_value = result["value"]
    low_value = result["low"]
    high_value = result["high"]

    pos_group = get_position_group(inputs["player_positions"])
    fitness_score = eng["fitness_composite"]
    prime_score = eng["prime_age_score"]

    # ── Layout: two column main ───────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        # ── Value Hero Card ────────────────────────────────────────────────
        st.markdown(f"""
            <div class='value-hero'>
                <div class='currency'>ESTIMATED MARKET VALUE</div>
                <div class='amount'>{format_value(predicted_value)}</div>
                <div class='band'>
                    Confidence Range: {format_value(low_value)} – {format_value(high_value)}
                </div>
            </div>
        """, unsafe_allow_html=True)

        # ── Key Metrics Row ────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(f"""
                <div class='metric-card'>
                    <div class='label'>Overall</div>
                    <div class='value'>{inputs['overall']}</div>
                    <div class='sub'>/ 100 FIFA Rating</div>
                </div>
            """, unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
                <div class='metric-card'>
                    <div class='label'>Potential</div>
                    <div class='value'>{inputs['potential']}</div>
                    <div class='sub'>+{eng['potential_gap']} headroom</div>
                </div>
            """, unsafe_allow_html=True)

        with m3:
            league_score = eng["league_prestige_score"]
            st.markdown(f"""
                <div class='metric-card'>
                    <div class='label'>League Tier</div>
                    <div class='value'>{league_score:.1f}</div>
                    <div class='sub'>/ 5.0 Prestige</div>
                </div>
            """, unsafe_allow_html=True)

        with m4:
            st.markdown(f"""
                <div class='metric-card'>
                    <div class='label'>Prime Score</div>
                    <div class='value'>{prime_score:.2f}</div>
                    <div class='sub'>Age {inputs['age']} · {pos_group}</div>
                </div>
            """, unsafe_allow_html=True)

        # ── Radar Chart ───────────────────────────────────────────────────
        st.markdown("<div class='section-header'>📊 Attribute Profile</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(radar_chart(inputs), width='stretch')

        # ── Prime Age Curve ───────────────────────────────────────────────
        st.markdown(
            f"<div class='section-header'>📈 Prime Age Curve — {pos_group}</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(age_curve_chart(inputs["age"], pos_group), width='stretch')
        st.markdown(
            "<div class='info-box'>The orange line shows where this player sits on their "
            "position's prime age curve. A score of 1.0 = peak prime years; "
            "the curve captures the market premium paid for players entering or "
            "at their prime vs. those in decline.</div>",
            unsafe_allow_html=True,
        )

    with col_right:
        # ── Fitness Gauge ─────────────────────────────────────────────────
        st.markdown("<div class='section-header'>💪 Fitness Assessment</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(fitness_gauge(fitness_score), width='stretch')

        # ── Fitness breakdown ──────────────────────────────────────────────
        st.markdown("**Physical Breakdown**")
        fitness_attrs = {
            "Stamina": inputs.get("power_stamina", 70),
            "Strength": inputs.get("power_strength", 65),
            "Agility": inputs.get("movement_agility", 68),
            "Acceleration": inputs.get("movement_acceleration", 73),
            "Sprint Speed": inputs.get("movement_sprint_speed", 71),
        }
        for attr_name, val in fitness_attrs.items():
            bar_pct = val
            color = "#52b788" if val >= 75 else "#f4a261" if val >= 55 else "#e76f51"
            st.markdown(f"""
                <div style='margin: 4px 0;'>
                    <div style='display:flex; justify-content:space-between; font-size:13px; color:#a8b4cf;'>
                        <span>{attr_name}</span><span style='color:{color};'>{val}</span>
                    </div>
                    <div style='background:#1e2130; border-radius:4px; height:6px; margin-top:2px;'>
                        <div style='background:{color}; width:{bar_pct}%; height:6px; border-radius:4px;'></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Feature influence summary ──────────────────────────────────────
        st.markdown("<div class='section-header'>🧠 Value Drivers</div>",
                    unsafe_allow_html=True)

        factors = [
            ("Overall Rating", inputs["overall"], "Higher = more valuable"),
            ("Potential Gap", f"+{eng['potential_gap']}", "Headroom for development"),
            ("League Prestige", f"{eng['league_prestige_score']:.1f}/5", "Market inflation by league"),
            ("Prime Age Score", f"{prime_score:.2f}", "Career stage premium"),
            ("Attacking Output", f"{eng['attacking_output_score']:.1f}", "Goals/chances quality"),
            ("Fitness Score", f"{fitness_score:.1f}", "Physical resilience"),
        ]
        for name, val, desc in factors:
            st.markdown(f"""
                <div style='display:flex; justify-content:space-between; align-items:center;
                            padding: 8px 0; border-bottom: 1px solid #1e2130; font-size:13px;'>
                    <div>
                        <span style='color:#e8eaed; font-weight:600;'>{name}</span><br>
                        <span style='color:#636e8a; font-size:11px;'>{desc}</span>
                    </div>
                    <span style='color:#7eb5f5; font-weight:700;'>{val}</span>
                </div>
            """, unsafe_allow_html=True)

    
    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
        <div style='text-align:center; color:#636e8a; font-size:12px; padding:10px 0;'>
            FootballIQ · Built with XGBoost + Streamlit ·
            Data: FIFA 15–23 Player Dataset (Kaggle) ·
            Predictions are estimates for educational/analytical purposes only
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
