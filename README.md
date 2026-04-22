# World Cup Match Outcome Predictor

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-green)

A machine learning web app that predicts FIFA World Cup match outcomes — Win, Draw, or Loss — from any team's perspective, trained on historical World Cup data from 1930 to 2018.

---

## Demo

> **Predict page:** select two teams and a tournament stage, get Win / Draw / Loss probabilities as an interactive bar chart.

![Predict page](data/processed/feature_importance.png)

---

## Project Structure

```
worldcup-predictor/
├── app.py                          # Streamlit app
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── WorldCupMatches.csv     # FIFA World Cup matches 1930–2018
│   │   └── fifa_ranking.csv        # FIFA rankings 1993–2018
│   └── processed/
│       ├── features.csv            # Engineered feature matrix
│       ├── confusion_matrices.png
│       └── feature_importance.png
├── models/
│   └── best_model.pkl              # Saved best model (Random Forest pipeline)
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb     # Model training, evaluation, and selection
└── src/
    ├── data_loader.py
    ├── features.py
    ├── train.py
    └── predict.py
```

---

## Approach

**Team-centric data expansion**
Each match is expanded into two rows — one per team's perspective — so the model learns symmetric, team-centric patterns rather than arbitrary team1/team2 ordering. The target label (`outcome`) is always from the perspective of the row's team: `1 = win`, `0 = draw`, `-1 = loss`.

**No-leakage feature engineering**
All historical features (win rate, goals scored, goals conceded, head-to-head record) are computed using only past matches relative to each World Cup year. No future information leaks into training.

**Host country signal**
Since the World Cup has no home/away concept beyond the host nation, an `is_host` flag is added. Host teams win 71.6% of their matches — one of the strongest signals in the dataset.

**Model selection**
Three pipelines (StandardScaler + classifier) are trained and compared by 5-fold cross-validation accuracy:

| Model | CV Accuracy |
|---|---|
| Logistic Regression | ~57% |
| Random Forest | ~58% ✓ |
| XGBoost | ~58% |

Random Forest was selected as the best model. All three models score in a narrow band, which is consistent with football prediction literature — match outcomes are fundamentally noisy.

---

## Features

| Feature | Description |
|---|---|
| `team_win_rate` | Historical win rate in past World Cups (Bayesian-smoothed prior) |
| `team_avg_scored` | Average goals scored per match (smoothed) |
| `team_avg_conceded` | Average goals conceded per match (smoothed) |
| `h2h_win_rate` | Win rate against this specific opponent in past World Cups (smoothed) |
| `rank_diff` | Team FIFA rank minus opponent FIFA rank (most recent available) |
| `is_host` | 1 if the team is the host country that year |
| `stage_enc` | Tournament stage: Group=0, R16=1, QF=2, SF=3, Final=4 |

Historical features use a weighted Bayesian prior (smoothing factor = 5) to avoid inflated estimates for teams with few appearances.

---

## Key Findings

- **FIFA ranking difference** is the single most predictive feature.
- **Goals history** (scored and conceded) is the second strongest signal.
- **Host advantage** is a strong positive signal — 71.6% win rate.
- **Draws are hard to predict** across all models. This is consistent with the broader football prediction literature, where draw prediction remains an open problem.
- Teams with fewer than 10 historical World Cup appearances are excluded from predictions to avoid small-sample bias.

---

## App Pages

**Predict**
Select two teams (filtered to those with ≥ 10 historical matches) and a tournament stage. The app computes features from historical data and outputs Win / Draw / Loss probabilities as an interactive Plotly bar chart alongside a clear predicted result.

**Model Performance**
Side-by-side confusion matrices for all three models, and a Random Forest feature importance chart with explanations.

**Historical Stats**
Full World Cup record for any team (matches, wins, draws, losses, win rate) and a head-to-head record lookup between any two teams.

---

## Getting Started

```bash
git clone <repo-url>
cd worldcup-predictor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **macOS only:** XGBoost requires OpenMP. If you see a `libxgboost.dylib` error, run:
> ```bash
> brew install libomp
> ```

To reproduce the model from scratch, run the notebooks in order:

```bash
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_model_training.ipynb
```

Then launch the app:

```bash
streamlit run app.py
```

---

## Limitations & Future Work

- **No player-level data.** Squad strength, injuries, and suspensions are not captured. Adding player ratings (e.g. from FIFA video game datasets) would likely improve accuracy significantly.
- **Elo ratings.** A team's Elo rating is a more principled measure of strength than raw FIFA rankings and could replace or supplement `rank_diff`.
- **2022 World Cup data not included.** The dataset ends at 2018. Incorporating Qatar 2022 would add ~64 more matches and the most recent form for all teams.
- **Neural network approaches.** Sequence models (LSTM, Transformer) trained on match histories could capture temporal form patterns that hand-crafted features miss.
- **Draw prediction.** All three models systematically under-predict draws. A specialised binary draw/no-draw classifier as a first stage could improve this.

---

## Author

Made by **Adham Khaled**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/your-profile)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?logo=github)](https://github.com/your-username)
