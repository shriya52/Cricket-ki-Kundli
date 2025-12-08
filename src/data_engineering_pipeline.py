import pandas as pd
import os
from sklearn.model_selection import train_test_split

print("🚀 Loading IPL dataset...")

# ============================
# 1. LOAD DATA SAFELY
# ============================
df = pd.read_csv(
    "data/processed/ipl_master_dataset.csv",
    low_memory=False
)

print("Dataset loaded:", df.shape)

# ============================
# 2. BASIC CLEANING
# ============================
df = df.drop_duplicates().reset_index(drop=True)

# ----------------------------
# Compute final inning score (target for projected score)
# ----------------------------
print("⏳ Computing inning final score...")

final_scores = (
    df.groupby(["ID", "innings"])["total_run"]
      .sum()
      .rename("inning_final_score")
      .reset_index()
)

df = df.merge(final_scores, on=["ID", "innings"], how="left")

print("Final score column added!")

# ============================
# 3. PREPARE FOLDERS
# ============================
os.makedirs("data_cleaned/win_model", exist_ok=True)
os.makedirs("data_cleaned/score_model", exist_ok=True)

print("📁 Output folders ready.")

# ============================
# 4. WIN PROBABILITY MODEL
# ============================
print("🔹 Preparing Win Probability dataset...")

TARGET_WIN = "WinningTeam"

X_win = df.drop(columns=[TARGET_WIN, "inning_final_score"])
y_win = df[TARGET_WIN]

# SPLIT
X_train_win, X_test_win, y_train_win, y_test_win = train_test_split(
    X_win, y_win, test_size=0.2, random_state=42
)

# CLEAN NUMERIC ONLY
numeric_cols_win = X_train_win.select_dtypes(include=["number"]).columns

win_means = X_train_win[numeric_cols_win].mean()

X_train_win[numeric_cols_win] = X_train_win[numeric_cols_win].fillna(win_means)
X_test_win[numeric_cols_win] = X_test_win[numeric_cols_win].fillna(win_means)

# SAVE
X_train_win.to_csv("data_cleaned/win_model/X_train_win.csv", index=False)
X_test_win.to_csv("data_cleaned/win_model/X_test_win.csv", index=False)
y_train_win.to_csv("data_cleaned/win_model/y_train_win.csv", index=False)
y_test_win.to_csv("data_cleaned/win_model/y_test_win.csv", index=False)

print("✅ Win Probability dataset saved.")

# ============================
# 5. PROJECTED SCORE MODEL
# ============================
print("🔹 Preparing Projected Score dataset...")

TARGET_SCORE = "inning_final_score"

X_score = df.drop(columns=[TARGET_SCORE, "WinningTeam"])
y_score = df[TARGET_SCORE]

# SPLIT
X_train_score, X_test_score, y_train_score, y_test_score = train_test_split(
    X_score, y_score, test_size=0.2, random_state=42
)

# CLEAN NUMERIC ONLY
numeric_cols_score = X_train_score.select_dtypes(include=["number"]).columns

score_means = X_train_score[numeric_cols_score].mean()

X_train_score[numeric_cols_score] = X_train_score[numeric_cols_score].fillna(score_means)
X_test_score[numeric_cols_score] = X_test_score[numeric_cols_score].fillna(score_means)

# SAVE
X_train_score.to_csv("data_cleaned/score_model/X_train_score.csv", index=False)
X_test_score.to_csv("data_cleaned/score_model/X_test_score.csv", index=False)
y_train_score.to_csv("data_cleaned/score_model/y_train_score.csv", index=False)
y_test_score.to_csv("data_cleaned/score_model/y_test_score.csv", index=False)

print("✅ Projected Score dataset saved.")

# ============================
# DONE
# ============================
print("\n🎉 ALL DATASETS HAVE BEEN CLEANED, SPLIT AND SAVED SUCCESSFULLY!")
