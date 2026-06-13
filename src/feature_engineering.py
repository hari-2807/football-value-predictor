"""
feature_engineering.py — Create domain-driven features for the value prediction model.

WHY FEATURE ENGINEERING?
-------------------------
Raw FIFA attributes are highly correlated (pace ≈ sprint_speed ≈ acceleration).
Engineered features capture *business logic* that raw numbers miss, e.g.:
 • A 22-year-old striker with 85 overall is worth more than a 33-year-old with 87
   overall because of future sell-on value — `prime_age_score` captures this.
 • Two players at 80 overall can differ enormously in ceiling — `potential_gap`
   captures growth headroom, which scouts pay a premium for.
 • Market value inflates in top leagues — `league_prestige_score` embeds this.

ENGINEERED FEATURES (7 total — exceeds the minimum of 3)
---------------------------------------------------------
1. prime_age_score        — How close is the player to their positional prime?
2. potential_gap          — Headroom between potential and current overall
3. fitness_composite      — Weighted physical ability index (0–100)
4. attacking_output_score — Weighted attacking ability (position-adjusted)
5. league_prestige_score  — League tier score (UEFA coefficient + market size)
6. versatility_score      — Number of positions the player can play
7. physical_index         — Strength relative to body mass (functional power)
"""

import numpy as np
import pandas as pd

try:
    from src.config import (
        POSITION_GROUPS, PRIME_AGE_RANGES, FITNESS_WEIGHTS,
        ATTACKING_WEIGHTS, LEAGUE_PRESTIGE, DEFAULT_LEAGUE_PRESTIGE,
        LOG_TARGET, TARGET,
    )
except ModuleNotFoundError:
    from config import (
        POSITION_GROUPS, PRIME_AGE_RANGES, FITNESS_WEIGHTS,
        ATTACKING_WEIGHTS, LEAGUE_PRESTIGE, DEFAULT_LEAGUE_PRESTIGE,
        LOG_TARGET, TARGET,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Map FIFA position strings → position group
# ─────────────────────────────────────────────────────────────────────────────

def get_position_group(positions_str: str) -> str:
    """
    Convert a raw positions string like 'ST, LW' → broad group 'FW'.
    Takes the first listed position as the primary position.
    Falls back to 'FW' if unrecognised.
    """
    if pd.isna(positions_str) or not isinstance(positions_str, str):
        return "FW"

    primary = positions_str.split(",")[0].strip().upper()
    for group, codes in POSITION_GROUPS.items():
        if primary in codes:
            return group
    return "FW"


def add_position_group(df: pd.DataFrame) -> pd.DataFrame:
    """Add `position_group` column derived from `player_positions`."""
    df = df.copy()
    df["position_group"] = df["player_positions"].apply(get_position_group)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 1: Prime Age Score
# ─────────────────────────────────────────────────────────────────────────────

def _prime_age_score_single(age: int, group: str) -> float:
    """
    Compute a [0, 1] score for how 'prime' this age is for the given position.

    Logic
    -----
    The scoring curve is piecewise linear:
      0 below rising_start (too young, not ready)
      rises linearly to 1.0 at peak_start
      stays at 1.0 through peak_end (the 'plateau' prime years)
      falls linearly to 0 at decline_end (beyond career relevance)

    BUSINESS RATIONALE
    ------------------
    Transfer market prices embed *future* earning potential. A 24-year-old
    striker entering their prime commands a higher multiple over current
    ratings than a 31-year-old at equivalent ability.
    Source: Transfermarkt age-value regression studies; CIES Football Observatory
    reports on age-value curves by position.
    """
    rising_start, peak_start, peak_end, decline_end = PRIME_AGE_RANGES.get(
        group, (21, 25, 30, 34)
    )

    if age < rising_start:
        return max(0.0, (age - rising_start + 2) / 3)   # Slight credit for youth
    elif age < peak_start:
        return (age - rising_start) / (peak_start - rising_start)
    elif age <= peak_end:
        return 1.0
    elif age <= decline_end:
        return 1.0 - (age - peak_end) / (decline_end - peak_end)
    else:
        return 0.0


def add_prime_age_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add `prime_age_score` column."""
    df = df.copy()
    if "position_group" not in df.columns:
        df = add_position_group(df)
    df["prime_age_score"] = df.apply(
        lambda r: _prime_age_score_single(r["age"], r["position_group"]), axis=1
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 2: Potential Gap
# ─────────────────────────────────────────────────────────────────────────────

def add_potential_gap(df: pd.DataFrame) -> pd.DataFrame:
    """
    `potential_gap` = potential − overall

    BUSINESS RATIONALE
    ------------------
    Clubs pay a premium for 'headroom'. A player at 75 overall with 90
    potential has high developmental upside; clubs expect to profit from
    reselling after development. This gap is a major driver of youth prices.
    Raw `potential` already appears in the model, but the *gap* captures
    the **interaction** between current ability and ceiling in a nonlinear way.
    """
    df = df.copy()
    df["potential_gap"] = (df["potential"] - df["overall"]).clip(lower=0)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 3: Fitness Composite
# ─────────────────────────────────────────────────────────────────────────────

def add_fitness_composite(df: pd.DataFrame) -> pd.DataFrame:
    """
    `fitness_composite` — weighted average of key physical attributes (0–100).

    Weights (from FITNESS_WEIGHTS config):
        stamina     0.25  — Most game-impacting physical stat; runs won/90
        strength    0.20  — 1v1 duels won; injury resilience
        agility     0.20  — Change-of-direction; press resistance
        acceleration 0.20 — Off-the-ball movement; pressing intensity
        sprint_speed 0.15 — Correlates with pace; slightly redundant but signals
                            explosive capacity

    BUSINESS RATIONALE
    ------------------
    Physically resilient players have lower injury risk → clubs value them more.
    FIFA attributes are scouts' best proxy for physical condition.
    This composite is also shown directly in the app as the 'Fitness Score'.
    """
    df = df.copy()
    composite = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, w in FITNESS_WEIGHTS.items():
        if col in df.columns:
            composite += df[col] * w
            total_weight += w
    # Normalise in case some columns are absent
    df["fitness_composite"] = (composite / total_weight).round(2) if total_weight > 0 else 50.0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 4: Attacking Output Score
# ─────────────────────────────────────────────────────────────────────────────

def add_attacking_output_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    `attacking_output_score` — weighted attacking ability index.

    Weights (from ATTACKING_WEIGHTS config):
        finishing    0.30  — Goals are the most monetised commodity in football
        dribbling    0.25  — Ball progression / key pass creation
        sprint_speed 0.20  — Threat behind defences
        crossing     0.15  — Wide deliveries / chance creation
        shot_power   0.10  — Long-range threat / strike power

    BUSINESS RATIONALE
    ------------------
    Goals win games and gate revenue. Strikers and attacking midfielders
    who score / create goals are disproportionately valued vs. their
    overall rating. This feature captures the *quality of offensive output*
    separately from the catch-all `shooting` or `pace` ratings.

    For GKs, this score will naturally be near 0 (GKs have ~30 in these
    attributes) — the model learns that GK value is driven by other features.
    """
    df = df.copy()
    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, w in ATTACKING_WEIGHTS.items():
        if col in df.columns:
            score += df[col] * w
            total_weight += w
    df["attacking_output_score"] = (score / total_weight).round(2) if total_weight > 0 else 50.0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 5: League Prestige Score
# ─────────────────────────────────────────────────────────────────────────────

def add_league_prestige_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    `league_prestige_score` — float 1–5 encoding the league's global prestige.

    BUSINESS RATIONALE
    ------------------
    Transfer market values are *not* league-neutral. An 80-rated player in
    the Premier League is worth 2–3× the equivalent rating in the Austrian
    Bundesliga due to: broadcasting revenue, sponsorship, global fanbase.
    This feature encodes that structural inflation rather than relying on
    the model to infer it from club names (which change every window).

    Source: UEFA club coefficient rankings, Transfermarkt studies on
    league-level transfer inflation (average fee by league tier).
    """
    df = df.copy()
    df["league_prestige_score"] = (
        df["league_name"].map(LEAGUE_PRESTIGE).fillna(DEFAULT_LEAGUE_PRESTIGE)
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 6: Versatility Score
# ─────────────────────────────────────────────────────────────────────────────

def add_versatility_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    `versatility_score` — count of distinct positions the player can fill.

    BUSINESS RATIONALE
    ------------------
    Squad depth is limited by roster rules (e.g. 25-man squad). Versatile
    players who cover multiple positions are *more* squad-efficient. Managers
    pay a premium for players who can fill gaps in different tactical systems.
    Real-world example: Trent Alexander-Arnold (RB + midfielder) commands
    outsized value partly due to flexibility.
    """
    df = df.copy()
    if "player_positions" in df.columns:
        df["versatility_score"] = df["player_positions"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) else 1
        )
    else:
        df["versatility_score"] = 1
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 7: Physical Index (strength-to-weight ratio adjusted)
# ─────────────────────────────────────────────────────────────────────────────

def add_physical_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    `physical_index` — functional power metric combining body type and strength.

    Formula:  (power_strength × physic) / (weight_kg / height_cm)

    Normalised to 0–100 range within the dataset.

    BUSINESS RATIONALE
    ------------------
    Two players with the same `strength` rating can have very different
    physical presences. A 90kg/185cm centre-back with 80 strength is a
    different physical proposition from a 68kg/170cm winger with 80 strength.
    This captures *functional* physical dominance relevant for duels and
    aerial ability — key for CB and ST valuations.
    """
    df = df.copy()
    height = df["height_cm"].replace(0, np.nan).fillna(180)
    weight = df["weight_kg"].replace(0, np.nan).fillna(75)
    strength = df.get("power_strength", df.get("strength", pd.Series(70, index=df.index)))
    physic = df.get("physic", pd.Series(70, index=df.index))

    raw_index = (strength * physic) / (weight / height)

    # Scale to 0–100 within the dataset (min-max)
    mn, mx = raw_index.min(), raw_index.max()
    if mx > mn:
        df["physical_index"] = ((raw_index - mn) / (mx - mn) * 100).round(2)
    else:
        df["physical_index"] = 50.0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# CATEGORICAL ENCODING
# ─────────────────────────────────────────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode `preferred_foot` and `position_group` for the model.
    Store the mappings as column-level attributes (used by the app).
    """
    df = df.copy()

    # Preferred foot: Right → 1, Left → 0, Unknown → 1 (modal)
    foot_map = {"Right": 1, "Left": 0}
    df["preferred_foot_enc"] = df["preferred_foot"].map(foot_map).fillna(1).astype(int)

    # Position group: ordinal from tactical depth (GK=0 ... FW=5)
    pos_map = {"GK": 0, "CB": 1, "FB": 2, "CM": 3, "WM": 4, "FW": 5}
    if "position_group" not in df.columns:
        df = add_position_group(df)
    df["position_group_enc"] = df["position_group"].map(pos_map).fillna(5).astype(int)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# LOG TRANSFORM THE TARGET
# ─────────────────────────────────────────────────────────────────────────────

def add_log_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add `log_value_eur` = log1p(value_eur).

    RATIONALE
    ---------
    Market values are right-skewed (Messi > €100M, most players < €5M).
    Log-transforming the target reduces heteroscedasticity, improves
    RMSE metrics and makes tree-splits more balanced. We exponentiate
    predictions back (expm1) when reporting to users.
    """
    df = df.copy()
    if TARGET in df.columns:
        df[LOG_TARGET] = np.log1p(df[TARGET])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def engineer_all_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Run all feature engineering steps in sequence.

    Parameters
    ----------
    df : cleaned DataFrame from data_processing.py
    verbose : print progress

    Returns
    -------
    DataFrame with all engineered features added.
    """
    steps = [
        ("Position Group", add_position_group),
        ("Prime Age Score", add_prime_age_score),
        ("Potential Gap", add_potential_gap),
        ("Fitness Composite", add_fitness_composite),
        ("Attacking Output Score", add_attacking_output_score),
        ("League Prestige Score", add_league_prestige_score),
        ("Versatility Score", add_versatility_score),
        ("Physical Index", add_physical_index),
        ("Categorical Encoding", encode_categoricals),
        ("Log-transform Target", add_log_target),
    ]

    for name, fn in steps:
        df = fn(df)
        if verbose:
            print(f"  ✓ {name}")

    if verbose:
        print(f"\n  Dataset now has {df.shape[1]} columns ({df.shape[0]:,} rows)")

    return df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_processing import load_and_clean  # noqa
    df_clean = load_and_clean(verbose=False)
    df_feat = engineer_all_features(df_clean)
    print(df_feat[["short_name", "age", "overall", "value_eur",
                    "prime_age_score", "potential_gap", "fitness_composite",
                    "attacking_output_score", "league_prestige_score",
                    "versatility_score", "physical_index"]].head(10))
