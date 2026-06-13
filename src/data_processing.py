"""
data_processing.py — Load, inspect and clean the raw FIFA player dataset.

DATASET
-------
Source  : Kaggle — stefanoleone992/fifa-23-complete-player-dataset
File    : male_players_legacy.csv
Rows    : ~120,000  (FIFA 15 through FIFA 23, one row per player-season)
Columns : 110+ attributes covering bio, technical, physical, GK stats, club/league info

CLEANING DECISIONS (documented for presentation)
-------------------------------------------------
1. Drop rows where market value < €10k  — sub-10k entries are youth/reserve
   players with barely any transfer activity; keeping them biases the model
   towards zero and adds label noise.
2. Age filter 15–45 — outliers outside this range are almost certainly data
   entry errors in older FIFA editions.
3. Overall rating 40–100 — same rationale; FIFA never legitimately uses < 40.
4. For numeric FIFA attributes, nulls appear mainly in GK columns for outfield
   players and vice-versa.  We impute with 0 because a striker's
   'goalkeeping_diving' is meaningfully zero (they never use it).
5. Preferred foot nulls (~0.2%) imputed with the modal value ('Right') —
   minimal impact on predictions.
6. We keep the multi-year data (one row per player-season) deliberately:
   it naturally augments training data and lets the model learn how
   attribute trajectories affect value at different career stages.
7. Duplicate rows (same player, same year, same club) are dropped.
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from src.config import (
        RAW_DATA_FILE, PROCESSED_DATA_FILE, MIN_MARKET_VALUE,
        MIN_AGE, MAX_AGE, MIN_OVERALL, MAX_OVERALL,
        CORE_FEATURES, DETAILED_MOVEMENT, DETAILED_POWER,
        DETAILED_ATTACKING, DETAILED_SKILL, DETAILED_MENTALITY,
        DETAILED_DEFENDING, GK_FEATURES, CATEGORICAL_RAW, TARGET,
    )
except ModuleNotFoundError:
    from config import (
        RAW_DATA_FILE, PROCESSED_DATA_FILE, MIN_MARKET_VALUE,
        MIN_AGE, MAX_AGE, MIN_OVERALL, MAX_OVERALL,
        CORE_FEATURES, DETAILED_MOVEMENT, DETAILED_POWER,
        DETAILED_ATTACKING, DETAILED_SKILL, DETAILED_MENTALITY,
        DETAILED_DEFENDING, GK_FEATURES, CATEGORICAL_RAW, TARGET,
    )


# ─────────────────────────────────────────────
# COLUMNS WE KEEP FROM THE RAW FILE
# ─────────────────────────────────────────────
KEEP_COLS = (
    ["short_name", "long_name", "fifa_version", "player_positions",
     "overall", "potential", "value_eur", "wage_eur",
     "age", "dob", "height_cm", "weight_kg",
     "club_name", "league_name", "league_level",
     "nationality_name", "preferred_foot", "weak_foot", "skill_moves",
     "work_rate", "body_type", "real_face",
     "pace", "shooting", "passing", "dribbling", "defending", "physic"]
    + DETAILED_MOVEMENT
    + DETAILED_POWER
    + DETAILED_ATTACKING
    + DETAILED_SKILL
    + DETAILED_MENTALITY
    + DETAILED_DEFENDING
    + GK_FEATURES
)


def load_raw_data(filepath: str = RAW_DATA_FILE) -> pd.DataFrame:
    """
    Load the raw FIFA legacy CSV. Selects only the columns we need to
    reduce memory footprint (~120k rows × 110 cols → ~120k × 65 cols).

    Parameters
    ----------
    filepath : str
        Path to male_players_legacy.csv (downloaded from Kaggle).

    Returns
    -------
    pd.DataFrame with raw data.
    """
    print(f"Loading raw data from: {filepath}")

    # Read with low_memory=False to avoid mixed-type warnings on large file
    df = pd.read_csv(filepath, low_memory=False)
    print(f"  Raw shape: {df.shape}")

    # Retain only columns we defined; gracefully skip any that are absent
    available = [c for c in KEEP_COLS if c in df.columns]
    missing = [c for c in KEEP_COLS if c not in df.columns]
    if missing:
        print(f"  ⚠  Columns not found in CSV (will be skipped): {missing}")

    df = df[available].copy()
    print(f"  Shape after column selection: {df.shape}")
    return df


def clean_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Full cleaning pipeline. Returns a cleaned DataFrame with decisions logged.

    Steps
    -----
    1. Drop exact duplicates
    2. Filter on market value, age, overall rating
    3. Impute numeric GK/outfield cross-nulls with 0
    4. Impute categorical nulls with mode
    5. Convert data types
    6. Reset index
    """
    original_len = len(df)
    log = []

    # ── 1. Exact duplicates ──────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    log.append(f"Dropped {dropped:,} exact duplicate rows")

    # ── 2. Target variable: filter on market value ───────────────────────
    if TARGET in df.columns:
        before = len(df)
        df = df[df[TARGET] >= MIN_MARKET_VALUE].copy()
        log.append(
            f"Dropped {before - len(df):,} rows with value_eur < €{MIN_MARKET_VALUE:,}"
        )

    # ── 3. Age filter ────────────────────────────────────────────────────
    if "age" in df.columns:
        before = len(df)
        df = df[df["age"].between(MIN_AGE, MAX_AGE)].copy()
        log.append(
            f"Dropped {before - len(df):,} rows outside age range [{MIN_AGE}, {MAX_AGE}]"
        )

    # ── 4. Overall rating filter ─────────────────────────────────────────
    if "overall" in df.columns:
        before = len(df)
        df = df[df["overall"].between(MIN_OVERALL, MAX_OVERALL)].copy()
        log.append(
            f"Dropped {before - len(df):,} rows with overall outside [{MIN_OVERALL}, {MAX_OVERALL}]"
        )

    # ── 5. Numeric imputation ────────────────────────────────────────────
    # GK attributes are NaN for outfield players and vice-versa.
    # Imputing with 0 is semantically correct: an outfield player has
    # zero goalkeeping ability (from the model's perspective, 0 is a
    # meaningful signal, not a missing one).
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    null_counts_before = df[numeric_cols].isnull().sum().sum()
    df[numeric_cols] = df[numeric_cols].fillna(0)
    log.append(
        f"Imputed {null_counts_before:,} numeric nulls with 0 (GK↔outfield cross-zeros)"
    )

    # ── 6. Categorical imputation ────────────────────────────────────────
    for col in ["preferred_foot", "work_rate", "body_type"]:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            n_filled = df[col].isnull().sum()
            df[col] = df[col].fillna(mode_val)
            log.append(f"Filled {n_filled} nulls in '{col}' with mode='{mode_val}'")

    # ── 7. Type coercion ─────────────────────────────────────────────────
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        # Drop any rows where coercion produced NaN (shouldn't happen after filter)
        df = df.dropna(subset=[TARGET])

    if "age" in df.columns:
        df["age"] = df["age"].astype(int)

    # ── 8. Reset index ────────────────────────────────────────────────────
    df = df.reset_index(drop=True)

    # ── Summary ──────────────────────────────────────────────────────────
    if verbose:
        print("\n── Cleaning Summary ─────────────────────────────────────")
        for entry in log:
            print(f"  • {entry}")
        total_dropped = original_len - len(df)
        print(
            f"\n  Final shape : {df.shape}  "
            f"({total_dropped:,} rows removed, "
            f"{total_dropped / original_len:.1%} of raw data)"
        )
        print("─────────────────────────────────────────────────────────\n")

    return df


def get_null_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame showing null counts and percentages per column,
    sorted descending. Useful for EDA.
    """
    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df) * 100).round(2)
    report = pd.DataFrame(
        {"null_count": null_counts, "null_pct": null_pct}
    ).sort_values("null_count", ascending=False)
    return report[report["null_count"] > 0]


def get_outlier_report(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    IQR-based outlier detection for a list of numeric columns.
    Returns a summary DataFrame — useful for EDA presentation.
    """
    rows = []
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lower, 2),
                "upper_fence": round(upper, 2),
                "n_outliers": n_outliers,
                "pct_outliers": round(n_outliers / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("n_outliers", ascending=False)


def load_and_clean(filepath: str = RAW_DATA_FILE, verbose: bool = True) -> pd.DataFrame:
    """Convenience wrapper: load → clean → return."""
    df = load_raw_data(filepath)
    df = clean_data(df, verbose=verbose)
    return df


def save_processed(df: pd.DataFrame, filepath: str = PROCESSED_DATA_FILE) -> None:
    """Save the cleaned DataFrame to the processed data folder."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Saved processed data → {filepath}  ({df.shape[0]:,} rows)")


if __name__ == "__main__":
    df = load_and_clean()
    save_processed(df)
