# ⚽ FootballIQ  
## Football Player Market Value & Fitness Predictor

FootballIQ is an end-to-end machine learning project that predicts a football player’s **market transfer value (€)** and estimates their **fitness profile** using FIFA player data, domain-driven feature engineering, and a deployable Streamlit application [file:4][file:6].

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-ff4b4b?logo=streamlit)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io)
[![Dataset](https://img.shields.io/badge/Data-FIFA_15--23_%7C_120k_rows-green)](https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset)

---

## Why this project

Most player valuation discussions rely too heavily on headline overall ratings, even though real market value is also shaped by age, upside, physical profile, positional role, and league context [file:4][file:6]. This project was built to model that broader football logic in a structured ML workflow and expose it through an interactive app suitable for analysis, demonstration, and portfolio presentation [file:1][file:4].

---

## What this project demonstrates

- End-to-end **machine learning pipeline design** from raw data to deployable inference [file:4]
- **Data cleaning and preprocessing** on a large football dataset spanning FIFA 15 to FIFA 23 [file:4]
- **Feature engineering with domain knowledge**, including prime age, potential gap, league prestige, and versatility [file:4][file:6]
- Comparison of multiple regression models, with **XGBoost** selected as the primary predictor [file:4]
- Development of an **interactive Streamlit app** for real-time prediction and visual explanation [file:1][file:4]
- Clear project organisation using modular source files, notebooks, generated artifacts, and reproducible commands [file:1][file:4]

---

## Dataset

The model is trained on the **FIFA 23 Complete Player Dataset** from Kaggle, containing approximately 120,000 player-season records and more than 110 attributes across FIFA 15 to FIFA 23 [file:4].

| Item | Details |
|---|---|
| Source | [Kaggle — FIFA 23 Complete Player Dataset](https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset) [file:4] |
| Raw file | `male_players_legacy.csv` [file:4][file:6] |
| Target variable | `value_eur` [file:4][file:6] |
| Processed outputs | `players_processed.csv`, `players_features.csv` [file:4][file:6] |

> Place `male_players_legacy.csv` inside `data/raw/` before running the project [file:4][file:6].

---

## Pipeline summary

### 1. Data preparation
The workflow filters noisy records, constrains unrealistic values, handles role-specific edge cases such as goalkeeper attributes, and log-transforms the target variable to stabilise the value distribution for regression [file:4][file:6].

### 2. Feature engineering
The project creates football-specific features that move beyond raw ratings, including `prime_age_score`, `potential_gap`, `fitness_composite`, `attacking_output_score`, `league_prestige_score`, `versatility_score`, and `physical_index` [file:4][file:6].

### 3. Model training
Three models are compared: **XGBoost**, **Random Forest**, and **Ridge Regression**, with XGBoost positioned as the main production model for structured tabular data [file:4].

### 4. App deployment
A Streamlit interface loads `best_model.pkl` and `feature_list.pkl` to deliver live predictions through a browser-based UI launched from `app/streamlit_app.py` [file:1][file:6].

---

## Key engineered features

| Feature | Business intuition |
|---|---|
| `prime_age_score` | Captures how close a player is to the most valuable age window for their position [file:4][file:6] |
| `potential_gap` | Reflects future upside, an important driver of transfer premiums [file:4][file:6] |
| `fitness_composite` | Summarises physical readiness from stamina, strength, agility, acceleration, and sprint speed [file:4][file:6] |
| `attacking_output_score` | Represents monetisable attacking quality through weighted technical attributes [file:4][file:6] |
| `league_prestige_score` | Accounts for league-driven market inflation and visibility effects [file:4][file:6] |
| `versatility_score` | Rewards players who can operate across multiple positions [file:4][file:6] |
| `physical_index` | Encodes strength and body profile into a compact performance-oriented measure [file:4][file:6] |

---

## Models and evaluation

Because this is a **regression** task, accuracy is not an appropriate metric [file:4]. The project instead evaluates model quality using metrics that better reflect business relevance and predictive stability [file:4].

| Metric | Purpose |
|---|---|
| MAPE | Measures average percentage error and is the most business-readable metric here [file:4] |
| R² | Shows how much of the variance in market value is explained [file:4] |
| RMSE (€) | Quantifies typical error magnitude in euro terms [file:4] |
| MAE (€) | Provides a more robust absolute error measure with less sensitivity to outliers [file:4] |
| 5-fold CV | Checks generalisation across multiple validation folds [file:1][file:4] |

---

## Project structure

```text
football-value-predictor/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   └── male_players_legacy.csv
│   └── processed/
│       ├── null_analysis.png
│       ├── players_features.csv
│       └── players_processed.csv
├── models/
│   ├── best_model.pkl
│   ├── feature_list.pkl
│   └── test_sample.csv
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── config.py
│   ├── data_processing.py
│   ├── feature_engineering.py
│   └── model_training.py
├── Makefile
├── requirements.txt
└── README.md
```

---

## Run locally

### Clone the repository

```bash
git clone https://github.com/hari-2807/football-value-predictor.git
cd football-value-predictor
```

### Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Add the dataset

```text
data/raw/male_players_legacy.csv
```

### Run the notebooks in order

```text
notebooks/01_eda_and_cleaning.ipynb
notebooks/02_feature_engineering.ipynb
notebooks/03_model_training.ipynb
```

Expected outputs after successful execution [file:4][file:6]:

```text
models/best_model.pkl
models/feature_list.pkl
data/processed/players_processed.csv
data/processed/players_features.csv
```

### Launch the app

```bash
make app
```

The Makefile starts the Streamlit application on port `8501` using `app/streamlit_app.py` [file:1].

---

## Make commands

```bash
make install     # Install project dependencies
make notebooks   # Open Jupyter Notebook on port 8888
make train       # Execute all notebooks non-interactively
make app         # Launch the Streamlit app
make clean       # Remove generated CSV and PKL artifacts
```

These commands are defined directly in the project Makefile for convenience and reproducibility [file:1].

---

## Tech stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `XGBoost` · `Plotly` · `Streamlit` [file:4]

---

## Portfolio value

This project is a strong portfolio piece because it combines **data cleaning**, **feature engineering**, **model comparison**, **business-aware metric selection**, and **interactive deployment** in one coherent workflow [file:4][file:6]. It is especially relevant for roles in **data science**, **machine learning**, **analytics engineering**, and **sports analytics** where employers want to see both technical depth and product thinking [file:1][file:4].

---

## Author

**Hariharaan Murugesan Salaja**  
MSc Data Science and Analytics  
University of Hertfordshire

[LinkedIn](https://www.linkedin.com/in/hari-haraan-m-s/)
[GitHub](https://github.com/hari-2807)