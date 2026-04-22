import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Constants ────────────────────────────────────────────────────────────────

FEATURES = [
    "team_win_rate", "team_avg_scored", "team_avg_conceded",
    "h2h_win_rate", "rank_diff", "is_host", "stage_enc",
]

STAGE_ENC = {
    "Group Stage": 0,
    "Round of 16": 1,
    "Quarter-finals": 2,
    "Semi-finals": 3,
    "Final": 4,
}

OUTCOME_LABEL = {1: "Win", 0: "Draw", -1: "Loss"}
OUTCOME_COLOR = {"Win": "#2ecc71", "Draw": "#f39c12", "Loss": "#e74c3c"}

# ── Data / model loading ──────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/processed/features.csv")


@st.cache_data
def compute_globals(df: pd.DataFrame) -> dict:
    valid_ranks = df[df["team_rank"] < 209]["team_rank"]
    median_rank = float(valid_ranks.median()) if len(valid_ranks) else 50.0
    return {
        "win_rate": float((df["outcome"] == 1).mean()),
        "avg_scored": float(df["team_avg_scored"].mean()),
        "avg_conceded": float(df["team_avg_conceded"].mean()),
        "h2h": 0.5,
        "median_rank": median_rank,
    }


def _last_rank(df: pd.DataFrame, team: str, median_rank: float) -> float:
    rows = df[(df["team"] == team) & (df["team_rank"] < 209)].sort_values("year")
    return float(rows["team_rank"].iloc[-1]) if len(rows) else median_rank


SMOOTHING = 5


def _blend(n: int, team_stat: float, global_avg: float) -> float:
    return (n * team_stat + SMOOTHING * global_avg) / (n + SMOOTHING)


# ── Feature computation ───────────────────────────────────────────────────────

def compute_features(df: pd.DataFrame, g: dict, team: str, opponent: str, stage_enc: int) -> pd.DataFrame:
    team_rows = df[df["team"] == team]
    n_team = len(team_rows)

    raw_win_rate = float(team_rows["team_win_rate"].mean()) if n_team else g["win_rate"]
    raw_scored = float(team_rows["team_avg_scored"].mean()) if n_team else g["avg_scored"]
    raw_conceded = float(team_rows["team_avg_conceded"].mean()) if n_team else g["avg_conceded"]

    team_win_rate = _blend(n_team, raw_win_rate, g["win_rate"])
    team_avg_scored = _blend(n_team, raw_scored, g["avg_scored"])
    team_avg_conceded = _blend(n_team, raw_conceded, g["avg_conceded"])

    h2h = df[(df["team"] == team) & (df["opponent"] == opponent)]
    n_h2h = len(h2h)
    raw_h2h = float(h2h["h2h_win_rate"].mean()) if n_h2h else g["h2h"]
    h2h_win_rate = _blend(n_h2h, raw_h2h, g["h2h"])

    team_rank = _last_rank(df, team, g["median_rank"])
    opp_rank = _last_rank(df, opponent, g["median_rank"])
    rank_diff = team_rank - opp_rank

    return pd.DataFrame([{
        "team_win_rate": team_win_rate,
        "team_avg_scored": team_avg_scored,
        "team_avg_conceded": team_avg_conceded,
        "h2h_win_rate": h2h_win_rate,
        "rank_diff": rank_diff,
        "is_host": 0,
        "stage_enc": stage_enc,
    }])[FEATURES]


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_predict(df: pd.DataFrame, model, g: dict):
    st.title("Match Outcome Predictor")
    st.write("Select two teams and a stage to predict the match outcome.")

    match_counts = df["team"].value_counts()
    teams = sorted(match_counts[match_counts >= 10].index.tolist())

    col1, col2 = st.columns(2)
    with col1:
        team = st.selectbox("Team", teams, index=teams.index("Brazil") if "Brazil" in teams else 0)
    with col2:
        default_opp = teams.index("Germany") if "Germany" in teams else 1
        opponent = st.selectbox("Opponent", teams, index=default_opp)

    stage = st.selectbox("Stage", list(STAGE_ENC.keys()))

    if st.button("Predict", type="primary"):
        if team == opponent:
            st.warning("Please select two different teams.")
            return

        X = compute_features(df, g, team, opponent, STAGE_ENC[stage])

        # XGBoost model shifts labels: stored as {0,1,2} → map back to {-1,0,1}
        raw_pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        classes = model.classes_

        # Normalise class labels back to {-1, 0, 1} if XGBoost shifted them
        if set(classes) == {0, 1, 2}:
            label_map = {0: -1, 1: 0, 2: 1}
            classes_mapped = [label_map[c] for c in classes]
            predicted_outcome = OUTCOME_LABEL[label_map[raw_pred]]
        else:
            classes_mapped = list(classes)
            predicted_outcome = OUTCOME_LABEL[raw_pred]

        # Build probability dict keyed by Win/Draw/Loss
        prob_dict = {OUTCOME_LABEL[c]: p * 100 for c, p in zip(classes_mapped, proba)}

        # Labels make clear which team each bar refers to
        bar_labels = [f"{team} wins", "Draw", f"{opponent} wins"]
        bar_keys   = ["Win", "Draw", "Loss"]
        probs  = [prob_dict.get(k, 0) for k in bar_keys]
        colors = [OUTCOME_COLOR[k] for k in bar_keys]

        if predicted_outcome == "Win":
            winner_text = f"{team} wins"
        elif predicted_outcome == "Loss":
            winner_text = f"{opponent} wins"
        else:
            winner_text = "Draw"

        st.divider()
        st.metric(
            label=f"Predicted result — {team} vs {opponent} ({stage})",
            value=winner_text,
        )

        fig = go.Figure(go.Bar(
            x=probs,
            y=bar_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis=dict(range=[0, 110], title="Probability (%)"),
            yaxis=dict(title=""),
            height=250,
            margin=dict(l=10, r=80, t=10, b=10),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)


def page_model_performance():
    st.title("Model Performance")

    st.subheader("Confusion Matrices")
    st.image("data/processed/confusion_matrices.png", use_container_width=True)
    st.caption(
        "Each matrix shows how often each model predicted the correct outcome (diagonal) "
        "versus which outcomes it confused. Draws are the hardest class to predict correctly."
    )

    st.divider()

    st.subheader("Feature Importance")
    st.image("data/processed/feature_importance.png", use_container_width=True)
    st.caption(
        "Derived from the Random Forest model. Longer bars mean the feature contributed more "
        "to splitting decisions across all trees. Higher values = stronger predictor."
    )


def page_historical_stats(df: pd.DataFrame):
    st.title("Historical Stats")

    teams = sorted(df["team"].unique())
    team = st.selectbox("Select a team", teams)

    team_df = df[df["team"] == team]
    total = len(team_df)
    wins = (team_df["outcome"] == 1).sum()
    draws = (team_df["outcome"] == 0).sum()
    losses = (team_df["outcome"] == -1).sum()
    win_rate = wins / total if total else 0

    st.subheader(f"{team} — World Cup Record")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Matches", total)
    c2.metric("Wins", wins)
    c3.metric("Draws", draws)
    c4.metric("Losses", losses)
    c5.metric("Win Rate", f"{win_rate:.1%}")

    st.divider()
    st.subheader("Head-to-Head Record")

    opponents = sorted(df[df["team"] == team]["opponent"].unique())
    if not opponents:
        st.info("No head-to-head data available for this team.")
        return

    opponent = st.selectbox("Select opponent", opponents)

    h2h_df = team_df[team_df["opponent"] == opponent]
    h2h_total = len(h2h_df)

    if h2h_total == 0:
        st.info(f"No recorded matches between {team} and {opponent}.")
        return

    h2h_wins = (h2h_df["outcome"] == 1).sum()
    h2h_draws = (h2h_df["outcome"] == 0).sum()
    h2h_losses = (h2h_df["outcome"] == -1).sum()

    st.write(f"**{team} vs {opponent}** — {h2h_total} match(es)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Matches", h2h_total)
    d2.metric("Wins", h2h_wins)
    d3.metric("Draws", h2h_draws)
    d4.metric("Losses", h2h_losses)

    years = sorted(h2h_df["year"].unique())
    st.caption(f"Years played: {', '.join(str(y) for y in years)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="World Cup Predictor", page_icon="⚽", layout="centered")

    model = load_model()
    df = load_data()
    g = compute_globals(df)

    page = st.sidebar.radio(
        "Navigation",
        ["Predict", "Model Performance", "Historical Stats"],
    )

    if page == "Predict":
        page_predict(df, model, g)
    elif page == "Model Performance":
        page_model_performance()
    elif page == "Historical Stats":
        page_historical_stats(df)


if __name__ == "__main__":
    main()
