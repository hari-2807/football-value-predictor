"""
config.py — Central configuration for the Football Player Market Value Predictor.

All paths, feature lists, model hyperparameters and thresholds live here.
Import this module everywhere instead of hard-coding strings or numbers.
"""

import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, "male_players_legacy.csv")
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, "players_processed.csv")
MODEL_FILE = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_FILE = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_LIST_FILE = os.path.join(MODELS_DIR, "feature_list.pkl")
ENCODERS_FILE = os.path.join(MODELS_DIR, "encoders.pkl")

# ─────────────────────────────────────────────
# TARGET VARIABLE
# ─────────────────────────────────────────────
TARGET = "value_eur"
LOG_TARGET = "log_value_eur"   # We model this; exponentiate predictions at output

# ─────────────────────────────────────────────
# POSITION GROUPS
# Maps raw FIFA position codes → broad tactical groups
# ─────────────────────────────────────────────
POSITION_GROUPS = {
    "GK": ["GK"],
    "CB": ["CB"],
    "FB": ["LB", "RB", "LWB", "RWB"],
    "CM": ["CM", "CDM", "CAM", "DM"],
    "WM": ["LM", "RM"],
    "FW": ["CF", "ST", "LW", "RW", "LS", "RS", "LF", "RF"],
}

POSITION_GROUP_ORDER = ["GK", "CB", "FB", "CM", "WM", "FW"]

# Prime age window per position group: (rising_start, peak_start, peak_end, decline_end)
# Source: academic studies on sports performance + Transfermarkt analysis
PRIME_AGE_RANGES = {
    "GK": (22, 28, 33, 38),   # GKs peak later, fade slower
    "CB": (22, 26, 32, 36),
    "FB": (20, 23, 28, 33),   # High-energy role, peak early
    "CM": (21, 24, 30, 34),
    "WM": (20, 23, 29, 33),
    "FW": (19, 23, 28, 32),   # Pace-dependent role = earliest peak
}

# ─────────────────────────────────────────────
# RAW FEATURES FROM FIFA DATASET
# ─────────────────────────────────────────────
CORE_FEATURES = [
    "overall", "potential",
    "age", "height_cm", "weight_kg",
    "weak_foot", "skill_moves",
    "pace", "shooting", "passing", "dribbling", "defending", "physic",
]

DETAILED_MOVEMENT = [
    "movement_acceleration", "movement_sprint_speed",
    "movement_agility", "movement_reactions", "movement_balance",
]

DETAILED_POWER = [
    "power_shot_power", "power_jumping", "power_stamina",
    "power_strength", "power_long_shots",
]

DETAILED_ATTACKING = [
    "attacking_crossing", "attacking_finishing",
    "attacking_heading_accuracy", "attacking_short_passing", "attacking_volleys",
]

DETAILED_SKILL = [
    "skill_dribbling", "skill_curve", "skill_fk_accuracy",
    "skill_long_passing", "skill_ball_control",
]

DETAILED_MENTALITY = [
    "mentality_aggression", "mentality_interceptions",
    "mentality_positioning", "mentality_vision", "mentality_penalties",
]

DETAILED_DEFENDING = [
    "defending_marking_awareness",
    "defending_standing_tackle", "defending_sliding_tackle",
]

GK_FEATURES = [
    "goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
    "goalkeeping_positioning", "goalkeeping_reflexes", "goalkeeping_speed",
]

CATEGORICAL_RAW = ["player_positions", "preferred_foot", "league_name", "nationality_name"]

ALL_RAW_NUMERIC = (
    CORE_FEATURES
    + DETAILED_MOVEMENT
    + DETAILED_POWER
    + DETAILED_ATTACKING
    + DETAILED_SKILL
    + DETAILED_MENTALITY
    + DETAILED_DEFENDING
    + GK_FEATURES
)

# ─────────────────────────────────────────────
# ENGINEERED FEATURES  (created by feature_engineering.py)
# ─────────────────────────────────────────────
ENGINEERED_FEATURES = [
    "prime_age_score",        # Continuous 0–1; peaks at positional prime age
    "potential_gap",          # potential − overall  → upside ceiling
    "fitness_composite",      # Weighted physical composite (0–100 scale)
    "attacking_output_score", # Weighted attacking ability index (position-adjusted)
    "league_prestige_score",  # Float 1–5 based on league UEFA tier
    "versatility_score",      # Count of positions player can play effectively
    "physical_index",         # BMI-adjusted strength-per-kg metric
]

# Final feature list fed to the models (raw + engineered + encoded)
MODEL_FEATURES = (
    CORE_FEATURES
    + DETAILED_MOVEMENT
    + DETAILED_POWER
    + DETAILED_ATTACKING
    + DETAILED_SKILL
    + DETAILED_MENTALITY
    + DETAILED_DEFENDING
    + GK_FEATURES
    + ENGINEERED_FEATURES
    + ["preferred_foot_enc", "position_group_enc"]  # Label-encoded categoricals
)

# ─────────────────────────────────────────────
# LEAGUE PRESTIGE SCORES  (1 = amateur → 5 = elite)
# Based on UEFA club coefficient rankings + market size
# ─────────────────────────────────────────────
LEAGUE_PRESTIGE = {
    "English Premier League": 5.0,
    "Spanish Primera Division": 5.0,
    "German 1. Bundesliga": 4.8,
    "Italian Serie A": 4.7,
    "French Ligue 1": 4.5,
    "Portuguese Primeira Liga": 4.0,
    "Dutch Eredivisie": 4.0,
    "Belgian First Division A": 3.8,
    "Turkish Süper Lig": 3.7,
    "Scottish Premiership": 3.5,
    "Russian Premier League": 3.5,
    "Ukrainian Premier League": 3.2,
    "Major League Soccer": 3.2,
    "Saudi Pro League": 3.5,
    "Greek Super League": 3.3,
    "Austrian Football Bundesliga": 3.0,
    "Swiss Super League": 3.0,
    "Danish Superliga": 2.8,
    "Norwegian Eliteserien": 2.8,
    "Swedish Allsvenskan": 2.7,
    "Brazilian Série A": 3.3,
    "Argentine Primera División": 3.0,
    "Mexican Liga MX": 3.1,
    "Chinese Super League": 2.8,
    "Japanese J1 League": 2.7,
    "South Korean K League 1": 2.5,
    "Egyptian Premier League": 2.3,
}
DEFAULT_LEAGUE_PRESTIGE = 2.5

# ─────────────────────────────────────────────
# FITNESS COMPOSITE WEIGHTS
# Rationale: stamina = most game-relevant physical attribute,
# strength and agility next (1-v-1 duels), speed last (important but
# correlates highly with sprint_speed/pace already in core features).
# ─────────────────────────────────────────────
FITNESS_WEIGHTS = {
    "power_stamina": 0.25,
    "power_strength": 0.20,
    "movement_agility": 0.20,
    "movement_acceleration": 0.20,
    "movement_sprint_speed": 0.15,
}

# ─────────────────────────────────────────────
# ATTACKING OUTPUT WEIGHTS
# Finishing is the most monetised skill in the market.
# ─────────────────────────────────────────────
ATTACKING_WEIGHTS = {
    "attacking_finishing": 0.30,
    "skill_dribbling": 0.25,
    "movement_sprint_speed": 0.20,
    "attacking_crossing": 0.15,
    "power_shot_power": 0.10,
}

# ─────────────────────────────────────────────
# DATA CLEANING THRESHOLDS
# ─────────────────────────────────────────────
MIN_MARKET_VALUE = 10_000       # €10k — below this is data noise
MIN_AGE = 15
MAX_AGE = 45
MIN_OVERALL = 40
MAX_OVERALL = 100

# ─────────────────────────────────────────────
# MODEL HYPER-PARAMETERS
# ─────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

XGB_PARAMS = {
    "n_estimators": 600,
    "max_depth": 6,
    "learning_rate": 0.04,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0,
}

RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

RIDGE_PARAMS = {"alpha": 10.0}
