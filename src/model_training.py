"""
model_training.py — Train, compare and persist the market value prediction models.

MODEL CHOICES & JUSTIFICATION
------------------------------
We compare three models:

1. XGBoost (GBT)  ← PRIMARY MODEL
   - Handles mixed features (numeric + encoded categorical) natively
   - Robust to outliers vs. linear models (market value has extreme outliers like Mbappe)
   - Captures nonlinear interactions (e.g., age × league_prestige × overall)
   - State-of-the-art on structured tabular data (kaggle benchmark literature)

2. Random Forest  ← COMPARISON MODEL
   - Good all-round baseline, same nonlinearity benefit
   - Slower and less accurate than XGBoost on this type of data, but provides
     a sanity check and is interpretable via feature importance
   - Tends to underfit in comparison — useful for illustrating boosting gains

3. Ridge Regression  ← LINEAR BASELINE
   - Establishes the 'floor': what can a linear model do?
   - Quick training, fully interpretable coefficients
   - Typically 10-15% worse R² on this problem due to strong nonlinearity

EVALUATION METRIC RATIONALE
----------------------------
We evaluate on:
  • RMSE (Root Mean Squared Error) — in log space (fair comparison)
  • MAE  (Mean Absolute Error) — robust to extreme outliers like elite players
  • R²   (Coefficient of Determination) — overall variance explained
  • MAPE (Mean Absolute Percentage Error) — most BUSINESS RELEVANT:
        "On average we're X% off on value prediction"
        A £5M error on a £100M player (5%) vs. a £500k player (1000%) are
        very different business errors — MAPE normalises for this.

We deliberately do NOT use accuracy — this is a regression problem.
"""

import os
import joblib
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

try:
    from src.config import (
        MODEL_FEATURES, LOG_TARGET, TARGET, MODELS_DIR,
        XGB_PARAMS, RF_PARAMS, RIDGE_PARAMS,
        RANDOM_STATE, TEST_SIZE, CV_FOLDS,
        MODEL_FILE, SCALER_FILE, FEATURE_LIST_FILE,
        PROCESSED_DATA_FILE,
    )
except ModuleNotFoundError:
    from config import (
        MODEL_FEATURES, LOG_TARGET, TARGET, MODELS_DIR,
        XGB_PARAMS, RF_PARAMS, RIDGE_PARAMS,
        RANDOM_STATE, TEST_SIZE, CV_FOLDS,
        MODEL_FILE, SCALER_FILE, FEATURE_LIST_FILE,
        PROCESSED_DATA_FILE,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%).  Clips true values away from 0."""
    y_true = np.clip(np.expm1(y_true), 1, None)   # Back to original scale
    y_pred = np.clip(np.expm1(y_pred), 1, None)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluate a fitted model on the hold-out set.
    Returns metrics dict in both log-scale and original-scale.
    """
    y_pred_log = model.predict(X_test)
    y_pred_orig = np.expm1(y_pred_log)
    y_test_orig = np.expm1(y_test)

    return {
        "rmse_log": float(np.sqrt(mean_squared_error(y_test, y_pred_log))),
        "mae_log": float(mean_absolute_error(y_test, y_pred_log)),
        "r2": float(r2_score(y_test, y_pred_log)),
        "rmse_eur": float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))),
        "mae_eur": float(mean_absolute_error(y_test_orig, y_pred_orig)),
        "mape": mape(y_test, y_pred_log),
    }


def print_metrics(name: str, metrics: dict) -> None:
    print(f"\n  ── {name} ─────────────────────────────────────")
    print(f"  R²       : {metrics['r2']:.4f}")
    print(f"  RMSE(log): {metrics['rmse_log']:.4f}")
    print(f"  MAE (log): {metrics['mae_log']:.4f}")
    print(f"  RMSE(€)  : €{metrics['rmse_eur']:,.0f}")
    print(f"  MAE  (€) : €{metrics['mae_eur']:,.0f}")
    print(f"  MAPE     : {metrics['mape']:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list]:
    """
    Select model features, drop any missing, return X, y, feature_list.
    """
    available_features = [f for f in MODEL_FEATURES if f in df.columns]
    missing = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing:
        print(f"  ⚠  {len(missing)} features absent from dataframe: {missing[:5]}...")

    df_model = df[available_features + [LOG_TARGET]].dropna()

    X = df_model[available_features]
    y = df_model[LOG_TARGET]

    return X, y, available_features


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_xgb() -> Pipeline:
    """XGBoost pipeline. No scaling needed — trees are scale-invariant."""
    return Pipeline([
        ("model", XGBRegressor(**XGB_PARAMS))
    ])


def build_rf() -> Pipeline:
    """Random Forest pipeline."""
    return Pipeline([
        ("model", RandomForestRegressor(**RF_PARAMS))
    ])


def build_ridge() -> Pipeline:
    """Ridge regression pipeline — needs scaling for fair regularisation."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(**RIDGE_PARAMS))
    ])


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING & COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def train_and_compare(df: pd.DataFrame, verbose: bool = True) -> dict:
    """
    Train all three models, evaluate on the hold-out test set,
    perform CV on the training set.

    Returns
    -------
    dict with keys: 'results', 'models', 'X_test', 'y_test', 'feature_list'
    """
    print("Preparing features...")
    X, y, feature_list = prepare_features(df)
    print(f"  Features: {len(feature_list)}  |  Samples: {len(X):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    model_defs = {
        "XGBoost": build_xgb(),
        "Random Forest": build_rf(),
        "Ridge Regression": build_ridge(),
    }

    results = {}
    models = {}

    for name, pipeline in model_defs.items():
        print(f"\nTraining {name}...")

        # Train
        pipeline.fit(X_train, y_train)

        # Hold-out evaluation
        test_metrics = evaluate_model(pipeline, X_test, y_test)

        # Cross-validation on training set (R² score)
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=CV_FOLDS,
            scoring="r2", n_jobs=-1
        )

        results[name] = {
            **test_metrics,
            "cv_r2_mean": float(cv_scores.mean()),
            "cv_r2_std": float(cv_scores.std()),
        }
        models[name] = pipeline

        if verbose:
            print_metrics(name, test_metrics)
            print(f"  CV R²    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return {
        "results": results,
        "models": models,
        "X_test": X_test,
        "y_test": y_test,
        "X_train": X_train,
        "y_train": y_train,
        "feature_list": feature_list,
    }


def select_best_model(results: dict) -> str:
    """Pick best model by test R² score."""
    return max(results, key=lambda k: results[k]["r2"])


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_importance(model, feature_list: list, top_n: int = 20) -> pd.DataFrame:
    """
    Extract feature importances from XGBoost or Random Forest.
    Returns a sorted DataFrame.
    """
    estimator = model.named_steps.get("model", model)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_)
    else:
        return pd.DataFrame()

    imp_df = pd.DataFrame(
        {"feature": feature_list, "importance": importances}
    ).sort_values("importance", ascending=False).head(top_n)

    imp_df["importance_pct"] = (imp_df["importance"] / imp_df["importance"].sum() * 100).round(2)
    return imp_df


# ─────────────────────────────────────────────────────────────────────────────
# PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────────

def save_best_model(model, feature_list: list) -> None:
    """Save the best model pipeline + feature list to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(feature_list, FEATURE_LIST_FILE)
    print(f"\n  ✓ Model saved   → {MODEL_FILE}")
    print(f"  ✓ Features saved → {FEATURE_LIST_FILE}")


def load_model():
    """Load the saved model pipeline."""
    model = joblib.load(MODEL_FILE)
    feature_list = joblib.load(FEATURE_LIST_FILE)
    return model, feature_list


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION UTILITIES  (used by the Streamlit app)
# ─────────────────────────────────────────────────────────────────────────────

def predict_value(model, feature_list: list, input_dict: dict) -> dict:
    """
    Make a single prediction from a dictionary of feature values.

    Parameters
    ----------
    model       : trained sklearn Pipeline
    feature_list: list of feature names the model expects
    input_dict  : dict mapping feature_name → value

    Returns
    -------
    dict with 'predicted_value_eur', 'predicted_log', 'confidence_range'
    """
    row = {f: input_dict.get(f, 0) for f in feature_list}
    X = pd.DataFrame([row])

    log_pred = model.predict(X)[0]
    value_eur = np.expm1(log_pred)

    # Approximate ±1 RMSE confidence interval in log space (from typical RMSE ~0.4)
    rmse_estimate = 0.40
    low = np.expm1(log_pred - rmse_estimate)
    high = np.expm1(log_pred + rmse_estimate)

    return {
        "predicted_value_eur": float(value_eur),
        "predicted_log": float(log_pred),
        "confidence_low": float(low),
        "confidence_high": float(high),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY TABLE HELPER
# ─────────────────────────────────────────────────────────────────────────────

def results_to_df(results):
    rows = []
    for model_name, m in results.items():
        rows.append({
            "Model":       model_name,
            "R²":          round(m["r2"],       4),
            "RMSE (log)":  round(m["rmse_log"], 4),
            "MAE (log)":   round(m["mae_log"],  4),
            "RMSE (€M)":   round(m["rmse_eur"] / 1_000_000, 2),
            "MAE (€M)":    round(m["mae_eur"]  / 1_000_000, 2),
            "MAPE (%)":    round(m["mape"],     2),
        })
    return pd.DataFrame(rows).sort_values("R²", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data_processing import load_and_clean
    from src.feature_engineering import engineer_all_features

    print("=" * 60)
    print("  Football Player Value Predictor — Model Training")
    print("=" * 60)

    df = load_and_clean()
    df = engineer_all_features(df)

    output = train_and_compare(df)
    results = output["results"]

    print("\n\n" + "=" * 60)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 60)
    comparison = results_to_df(results)
    print(comparison.to_string(index=False))

    best_name = select_best_model(results)
    best_model = output["models"][best_name]
    print(f"\n  🏆  Best model: {best_name}")

    print("\n  Top 15 Feature Importances:")
    imp = get_feature_importance(best_model, output["feature_list"])
    print(imp[["feature", "importance_pct"]].head(15).to_string(index=False))

    save_best_model(best_model, output["feature_list"])
