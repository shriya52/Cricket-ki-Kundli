"# Cricket-ki-Kundli" 

CLEANED IPL DATA SET

This repository contains cleaned and split datasets created from the IPL ball-by-ball master file. These datasets are ready to be used for two machine learning tasks:

# Win Probability Prediction (Classification)

# Projected Score Prediction (Regression)

All preprocessing, target creation, and leakage-free splitting have already been done.

📁 Dataset Structure

data_cleaned/
│
├── win_model/
│   ├── X_train_win.csv
│   ├── X_test_win.csv
│   ├── y_train_win.csv
│   └── y_test_win.csv
│
└── score_model/
    ├── X_train_score.csv
    ├── X_test_score.csv
    ├── y_train_score.csv
    └── y_test_score.csv

These 8 files are the final cleaned inputs for model training.

🔀 How the Data Was Prepared
Win Probability Model

Target: WinningTeam

Split into train/test (80/20)

Numeric missing values filled using training means

Categorical columns untouched (to be encoded by model team)

Projected Score Model

Target: inning_final_score
(Computed as total runs in each inning)

Split into train/test (80/20)

Numeric missing values filled using training means

📥 How to Load the Datasets: 
import pandas as pd

X_train = pd.read_csv("data_cleaned/win_model/X_train_win.csv")
y_train = pd.read_csv("data_cleaned/win_model/y_train_win.csv")


X_train_score = pd.read_csv("data_cleaned/score_model/X_train_score.csv")
y_train_score = pd.read_csv("data_cleaned/score_model/y_train_score.csv")


Updated with Feature Engineering Details

This project now includes full feature engineering to improve training for:

Win Probability Prediction

Projected Score Prediction

Feature engineering is applied before splitting, ensuring no leakage and consistent features across training and testing datasets.

⚙️ Feature Engineering Added to the Dataset

The following new columns are automatically created inside data_engineering_pipeline.py and included in the cleaned datasets.

🟦 1. Shared Features (Used by BOTH models)

These features describe the match state at each delivery:

cumulative_runs

Total runs scored so far in the innings up to this ball.

over_decimal

Over converted to decimal (e.g., 10.3 → 10 + 3/6 = 10.5).

current_run_rate

Run rate at the current point in the innings
= cumulative_runs / overs_completed

wickets_fallen

Number of wickets lost so far.

wickets_remaining

Remaining wickets (10 − wickets_fallen).

overs_remaining

Overs left in the innings (20 − overs bowled).

phase

Game phase:

Powerplay (0–6)

Middle overs (6–15)

Death overs (15–20)

🟩 2. Projected Score Features (Regression Model)

These help predict final innings score:

last_12_balls_runs

Runs scored in the last 12 balls (= 2 overs).
Shows current momentum.

acceleration

Difference between short-term momentum and long-term run rate:
(last_12_balls_runs / 2) − current_run_rate

This indicates if the batting team is accelerating or slowing down.

🟧 3. Win Probability Features (Classification Model)

These features help model the chasing scenario in second innings:

inning_total

Final score of each inning (computed from ball-by-ball data).

target

Applicable only in 2nd innings.
Equals the 1st innings’ final score.

required_run_rate (RRR)

Runs required per over:
(target − cumulative_runs) / overs_remaining

run_rate_diff

Difference between current R.R. and required R.R.:
current_run_rate − required_run_rate

A strong indicator of win/loss probability.

.

🧠 How To Use These Features
For Win Probability Model (Classification)

Suggested ML models:

XGBoostClassifier

RandomForestClassifier

Logistic Regression

Important features:

current_run_rate

required_run_rate

run_rate_diff

wickets_remaining

overs_remaining

phase

For Projected Score Model (Regression)

Suggested ML models:

XGBoostRegressor

RandomForestRegressor

GradientBoostingRegressor

Important features:

current_run_rate

last_12_balls_runs

acceleration

phase

wickets_remaining


🤝 How to Contribute

We welcome contributions from all team members!
To ensure smooth collaboration, please follow the workflow below.

🟦 1. Clone the Repository
git clone <repo-url>
cd Cricket-ki-Kundli

🟧 2. Install Git LFS (Required for Large CSV Files)
git lfs install


This ensures you download the actual datasets instead of pointer files.

🟩 3. Create a New Branch for Your Work

Do not work directly on main.

git checkout -b your-feature-name


Examples:

win-prob-model

projected-score-model

frontend-ui

deployment-api

🟨 4. Make Your Changes

Depending on your role:

Data Engineers

Update src/data_engineering_pipeline.py

Add/remove features

Regenerate cleaned datasets (data_cleaned/) only if necessary

Document major changes in README

ML/Model Team

Create notebooks inside /notebooks

Train models using the files in data_cleaned/

Save trained models into /models (optional)

Update the README with model details, metrics, charts

Frontend / API Team

Work inside /app or /api folder

Integrate the trained models

Document usage instructions

🟦 6. Commit Your Changes

Use meaningful commit messages.

git add .
git commit -m "Describe what you changed"


Examples:

"Add new momentum features to FE pipeline"

"Train XGBoost model for win probability"

"Build Streamlit UI for score prediction"

🟫 7. Push Your Branch
git push origin your-feature-name


If it’s your first push, Git will show you the correct upstream command.

🟩 8. Create a Pull Request (PR)

Go to GitHub → Pull Requests → New Pull Request

In your PR:

Describe what you changed

Mention affected files

Tag teammates for review

A PR gets merged after approval.

🟣 9. Resolve Conflicts if Needed

If GitHub reports merge conflicts:

Pull the latest main

Fix conflicts

Commit

Push again

We avoid force-pushing to main.

