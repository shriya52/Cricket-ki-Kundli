import streamlit as st
import pandas as pd
import joblib

# ================================
# LOAD MODELS & DATA
# ================================

score_model = joblib.load("score_model.pkl")
winner_model = joblib.load("winner_model.pkl")
score_scaler = joblib.load("score_scaler.pkl")
winner_scaler = joblib.load("winner_scaler.pkl")

team_batting_strength = joblib.load("team_batting_strength_clean.pkl")
team_bowling_strength = joblib.load("team_bowling_strength_clean.pkl")
venue_stats = joblib.load("venue_stats.pkl")

teams = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad"
]

venues = sorted(venue_stats["Venue"].unique())

# ================================
# HELPER FUNCTIONS
# ================================

def weather_modifier(weather):
    if weather == "Rainy":
        return 0.92
    elif weather == "Humid":
        return 0.97
    return 1.0


def confidence_label(p):
    if p < 0.35:
        return "Challenging"
    elif p < 0.5:
        return "Slightly Behind"
    elif p < 0.6:
        return "Even Game"
    elif p < 0.75:
        return "Advantage"
    else:
        return "Strong Position"


# ================================
# CASE 1 — PRE MATCH (WITH TOSS)
# ================================

def predict_prematch(team1, team2, venue, toss_winner, toss_decision):

    venue_row = venue_stats[venue_stats["Venue"] == venue]
    if not venue_row.empty:
        base_rr = venue_row["avg_first_innings_score"].values[0] / 20
    else:
        base_rr = 7.5

    bat_strength = team_batting_strength.loc[
        team_batting_strength["Team"] == team1,
        "team_batting_strength"
    ].values[0]

    current_rr = base_rr * (0.9 + 0.2 * bat_strength)

    if toss_winner == team1 and toss_decision == "bat":
        current_rr += 0.25
    elif toss_winner == team2 and toss_decision == "bowl":
        current_rr += 0.15

    X_score = pd.DataFrame([{
        "runs_till_now": 0,
        "wickets_till_now": 0,
        "overs_left": 20,
        "wickets_left": 10,
        "current_run_rate": current_rr
    }])

    predicted_score = score_model.predict(
        score_scaler.transform(X_score)
    )[0]

    X_winner = pd.DataFrame([{
        "runs_till_now": 0,
        "wickets_till_now": 0,
        "overs_left": 20,
        "wickets_left": 10,
        "current_run_rate": current_rr,
        "predicted_final_score": predicted_score,
        "team_batting_strength": bat_strength,
        "team_bowling_strength": team_bowling_strength.loc[
            team_bowling_strength["Team"] == team2,
            "team_bowling_strength"
        ].values[0]
    }])

    win_prob = winner_model.predict_proba(
        winner_scaler.transform(X_winner)
    )[0][1]

    win_prob = max(0.05, min(win_prob, 0.95))

    return int(predicted_score - 15), int(predicted_score + 15), win_prob


# ================================
# CASE 2 — FIRST INNINGS LIVE
# ================================

def predict_first_innings(team1, team2, runs, wickets, overs, weather):

    overs_left = 20 - overs
    current_rr = runs / max(overs, 1)

    X_score = pd.DataFrame([{
        "runs_till_now": runs,
        "wickets_till_now": wickets,
        "overs_left": overs_left,
        "wickets_left": 10 - wickets,
        "current_run_rate": current_rr
    }])

    predicted_final = score_model.predict(
        score_scaler.transform(X_score)
    )[0]

    predicted_final *= weather_modifier(weather)

    X_winner = pd.DataFrame([{
        "runs_till_now": runs,
        "wickets_till_now": wickets,
        "overs_left": overs_left,
        "wickets_left": 10 - wickets,
        "current_run_rate": current_rr,
        "predicted_final_score": predicted_final,
        "team_batting_strength": team_batting_strength.loc[
            team_batting_strength["Team"] == team1,
            "team_batting_strength"
        ].values[0],
        "team_bowling_strength": team_bowling_strength.loc[
            team_bowling_strength["Team"] == team2,
            "team_bowling_strength"
        ].values[0]
    }])

    win_prob = winner_model.predict_proba(
        winner_scaler.transform(X_winner)
    )[0][1]

    if overs <= 8 and wickets <= 2 and current_rr >= 8:
        win_prob += 0.05

    win_prob = max(0.05, min(win_prob, 0.95))

    return int(predicted_final), win_prob


# ================================
# CASE 3 — SECOND INNINGS CHASE
# ================================

def predict_chase(team1, team2, runs, wickets, overs, target, weather):

    overs_left = 20 - overs
    wickets_left = 10 - wickets
    current_rr = runs / max(overs, 1)

    required_rr = (target - runs) / max(overs_left, 1)
    required_rr /= weather_modifier(weather)

    X_winner = pd.DataFrame([{
        "runs_till_now": runs,
        "wickets_till_now": wickets,
        "overs_left": overs_left,
        "wickets_left": wickets_left,
        "current_run_rate": current_rr,
        "predicted_final_score": target,
        "team_batting_strength": team_batting_strength.loc[
            team_batting_strength["Team"] == team1,
            "team_batting_strength"
        ].values[0],
        "team_bowling_strength": team_bowling_strength.loc[
            team_bowling_strength["Team"] == team2,
            "team_bowling_strength"
        ].values[0]
    }])

    win_prob = winner_model.predict_proba(
        winner_scaler.transform(X_winner)
    )[0][1]

    if overs <= 8 and wickets <= 2 and required_rr <= 8.5:
        win_prob += 0.05

    if required_rr <= 5 and overs_left <= 5 and wickets_left >= 6:
        win_prob = max(win_prob, 0.85)

    if required_rr <= 4 and overs_left <= 4 and wickets_left >= 7:
        win_prob = max(win_prob, 0.92)

    if overs_left <= 2 and wickets_left <= 3:
        pressure = "HIGH"
    elif required_rr < 8 and wickets_left >= 5:
        pressure = "LOW"
    elif required_rr < 11:
        pressure = "MEDIUM"
    else:
        pressure = "HIGH"

    win_prob = max(0.05, min(win_prob, 0.95))

    return win_prob, required_rr, pressure


# ================================
# STREAMLIT UI
# ================================

st.set_page_config("Cricket Match Predictor", layout="centered")
st.title("🏏 Cricket Match Predictor")

st.caption("Predictions update dynamically as match context evolves")

tab1, tab2, tab3 = st.tabs(["Pre-Match", "First Innings", "Chase"])

# ---- PRE MATCH ----
with tab1:
    t1 = st.selectbox("Batting Team", teams, key="pm_t1")
    t2 = st.selectbox("Bowling Team", teams, key="pm_t2")
    v = st.selectbox("Venue", venues, key="pm_v")
    toss_winner = st.selectbox("Toss Winner", [t1, t2], key="pm_tw")
    toss_decision = st.selectbox("Toss Decision", ["bat", "bowl"], key="pm_td")

    if st.button("Predict Pre-Match", key="pm_btn"):
        lo, hi, p = predict_prematch(t1, t2, v, toss_winner, toss_decision)
        st.success(f"Expected Score Range: {lo} – {hi}")
        st.info(f"{t1} Win Probability: {p*100:.1f}%")
        st.caption(f"Match Situation: {confidence_label(p)}")

# ---- FIRST INNINGS ----
with tab2:
    t1 = st.selectbox("Batting Team", teams, key="fi_t1")
    t2 = st.selectbox("Bowling Team", teams, key="fi_t2")
    weather = st.selectbox("Weather", ["Dry", "Humid", "Rainy"], key="fi_w")

    runs = st.number_input("Runs", 0, key="fi_runs")
    wickets = st.number_input("Wickets Lost", 0, 10, key="fi_wk")
    overs = st.number_input("Overs Completed", 0.0, 20.0, step=0.1, key="fi_ov")

    if st.button("Predict First Innings", key="fi_btn"):
        s, p = predict_first_innings(t1, t2, runs, wickets, overs, weather)
        st.success(f"Projected Final Score: {s}")
        st.info(f"{t1} Win Probability: {p*100:.1f}%")
        st.caption(f"Match Situation: {confidence_label(p)}")

# ---- CHASE ----
with tab3:
    t1 = st.selectbox("Chasing Team", teams, key="ch_t1")
    t2 = st.selectbox("Bowling Team", teams, key="ch_t2")
    weather = st.selectbox("Weather", ["Dry", "Humid", "Rainy"], key="ch_w")

    target = st.number_input("Target", 1, key="ch_target")
    runs = st.number_input("Runs Scored", 0, key="ch_runs")
    wickets = st.number_input("Wickets Lost", 0, 10, key="ch_wk")
    overs = st.number_input("Overs Completed", 0.0, 20.0, step=0.1, key="ch_ov")

    if st.button("Predict Chase", key="ch_btn"):
        p, rrr, pres = predict_chase(t1, t2, runs, wickets, overs, target, weather)
        st.success(f"Win Probability: {p*100:.1f}%")
        st.warning(f"Required Run Rate: {rrr:.2f}")
        st.info(f"Pressure Level: {pres}")
        st.caption(f"Match Situation: {confidence_label(p)}")
