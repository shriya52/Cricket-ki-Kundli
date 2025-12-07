import pandas as pd

print("WEATHER FILE:")
print(pd.read_csv("ipl_weather.csv").head(), "\n")

print("WEATHER COLUMNS:")
print(pd.read_csv("ipl_weather.csv").columns, "\n")

print("MASTER DATASET COLUMNS:")
df = pd.read_csv("ipl_master_dataset.csv")
print(df.columns, "\n")

print("FILTERED WEATHER COLUMNS IN FINAL:")
print([c for c in df.columns if c in ['temp_c','humidity','wind_speed','clouds','pressure']])
