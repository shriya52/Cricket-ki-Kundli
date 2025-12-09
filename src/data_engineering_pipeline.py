import pandas as pd
import os
from sklearn.model_selection import train_test_split

# ==============================================================
# 1. Load Dataset
# ==============================================================

def load_dataset(path):
    print("📥 Loading dataset...")
    return pd.read_csv(path, low_memory=False)


# ==============================================================
# 2. Basic Cleaning
# ==============================================================

def basic_cleaning(df):
    print("🧹 Basic cleaning...")
    df = df.drop_duplicates().reset_index(drop=True)
    return df


# ==============================================================
# 3. Shared Feature Engineering (Used for both models)
# ==============================================================

def add_shared_features(df):
    print("⚙️ Adding shared features...")

    # Cumulative Runs in an innings
    df["cumulative_runs"] = df.groupby(["ID", "innings"])["total_run"].cumsum()

    # Decimal over number (e.g., 10.2 → 10 + 2/6)
    df["over_decimal"] = df["over_number"] + (df["ball_in_over"] / 6)

    # Current Run Rate
    df["current_run_rate"] = df["cumulative_runs"] / df["over_decimal"].replace(0, 1)

    # Wickets Fallen
    df["wickets_fallen"] = df.groupby(["ID", "innings"])["isWicketDelivery"].cumsum()

    # Wickets Remaining
    df["wickets_remaining"] = 10 - df["wickets_fallen"]

    # Overs Remaining (T20)
    df["overs_remaining"] = 20 - df["over_decimal"]

    # Inning Phase
    df["phase"] = pd.cut(
        df["over_decimal"],
        bins=[0, 6, 15, 20],
        labels=["Powerplay", "Middle", "Death"],
        include_lowest=True
    )

    return df


# ==============================================================
# 4. Projected Score Feature Engineering
# ==============================================================

def add_projected_score_features(df):
    print("📈 Adding projected score features...")

    # Runs in last 12 balls (~2 overs)
    df["last_12_balls_runs"] = (
        df.groupby(["ID", "innings"])["total_run"]
          .rolling(window=12, min_periods=1)
          .sum()
          .reset_index(level=[0, 1], drop=True)
    )

    # Acceleration (momentum)
    df["acceleration"] = (df["last_12_balls_runs"] / 2) - df["current_run_rate"]

    return df


# ==============================================================
# 5. Win Probability Feature Engineering
# ==============================================================

def add_win_probability_features(df):
    print("🎯 Adding win probability features...")

    # Compute inning totals (final score)
    inning_totals = df.groupby(["ID", "innings"])["total_run"].sum().reset_index()
    inning_totals.rename(columns={"total_run": "inning_total"}, inplace=True)

    df = df.merge(inning_totals, on=["ID", "innings"], how="left")

    # Target only applies to 2nd innings
    df["target"] = df.groupby("ID")["inning_total"].shift(1)

    # Required Run Rate
    df["required_run_rate"] = (
        (df["target"] - df["cumulative_runs"]) /
        df["overs_remaining"].replace(0, 0.1)
    )

    # Run Rate Difference
    df["run_rate_diff"] = df["current_run_rate"] - df["required_run_rate"]

    return df


# ==============================================================
# 6. Prepare Final Datasets
# ==============================================================

def prepare_datasets(df):
    print("📦 Preparing final datasets...")

    # Create inning_final_score for projected score model
    df["inning_final_score"] = df.groupby(["ID", "innings"])["total_run"].transform("sum")

    # WIN MODEL inputs
    X_win = df.drop(columns=["WinningTeam", "inning_final_score"])
    y_win = df["WinningTeam"]

    # SCORE MODEL inputs
    X_score = df.drop(columns=["WinningTeam"])
    y_score = df["inning_final_score"]

    return X_win, y_win, X_score, y_score


# ==============================================================
# 7. Split + Clean Numeric Columns (No Leakage)
# ==============================================================

def split_and_clean(X, y, output_folder):

    print(f"✂️ Splitting dataset for: {output_folder}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Numeric-only cleaning
    numeric_cols = X_train.select_dtypes(include=["number"]).columns
    means = X_train[numeric_cols].mean()

    X_train[numeric_cols] = X_train[numeric_cols].fillna(means)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(means)

    os.makedirs(output_folder, exist_ok=True)

    X_train.to_csv(f"{output_folder}/X_train.csv", index=False)
    X_test.to_csv(f"{output_folder}/X_test.csv", index=False)
    y_train.to_csv(f"{output_folder}/y_train.csv", index=False)
    y_test.to_csv(f"{output_folder}/y_test.csv", index=False)

    print(f"✅ Saved cleaned datasets to {output_folder}")


# ==============================================================
# 8. Full Pipeline Runner
# ==============================================================

def run_pipeline():

    df = load_dataset("data/processed/ipl_master_dataset.csv")
    df = basic_cleaning(df)

    df = add_shared_features(df)
    df = add_projected_score_features(df)
    df = add_win_probability_features(df)

    X_win, y_win, X_score, y_score = prepare_datasets(df)

    split_and_clean(X_win, y_win, "data_cleaned/win_model")
    split_and_clean(X_score, y_score, "data_cleaned/score_model")

    print("\n🎉 PIPELINE COMPLETE — New datasets generated successfully!")


if __name__ == "__main__":
    run_pipeline()
