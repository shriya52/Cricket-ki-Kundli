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
