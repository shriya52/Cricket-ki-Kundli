import pandas as pd

# Load all datasets
bb = pd.read_csv("ball_by_ball.csv")
matches = pd.read_csv("matches.csv")
players = pd.read_csv("player_stats.csv")
stadiums = pd.read_csv("stadiums.csv")

# -----------------------------
# 1. MERGE BALL-BY-BALL + MATCHES
# -----------------------------
df = bb.merge(matches, on="ID", how="left")

# -----------------------------
# 2. MERGE STADIUM INFO
# -----------------------------
stadiums.rename(columns={"Stadium": "Venue"}, inplace=True)
df = df.merge(stadiums, on="Venue", how="left")

# -----------------------------
# 3. MERGE PLAYER STATS (BATTER)
# -----------------------------
players_bat = players.copy()
players_bat.columns = ["batter_" + c if c != "Player" else "batter" for c in players_bat.columns]

df = df.merge(players_bat, on="batter", how="left")

# -----------------------------
# 4. MERGE PLAYER STATS (BOWLER)
# -----------------------------
players_bowl = players.copy()
players_bowl.columns = ["bowler_" + c if c != "Player" else "bowler" for c in players_bowl.columns]

df = df.merge(players_bowl, on="bowler", how="left")

# -----------------------------
# 5. FEATURE ENGINEERING
# -----------------------------

# Over number as whole number
df["over_number"] = df["overs"].astype(int)

# Ball number inside over
df["ball_in_over"] = ((df["overs"] - df["over_number"]) * 10).round().astype(int)

# Phase of innings
def phase(o):
    if o < 6: return "powerplay"
    if o < 15: return "middle"
    return "death"

df["innings_phase"] = df["over_number"].apply(phase)

# Is boundary
df["is_boundary"] = df["batsman_run"].apply(lambda x: 1 if x in [4, 6] else 0)

# -----------------------------
# 6. SAVE FINAL DATASET
# -----------------------------
df.to_csv("ipl_master_dataset.csv", index=False)

print("\nSUCCESS: Created ipl_master_dataset.csv")
print("Rows:", len(df))
print("Columns:", len(df.columns))
