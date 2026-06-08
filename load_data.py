import pandas as pd

path = r"dataset\predictive_maintenance.csv"

df = pd.read_csv(path)

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.replace("[", "").str.replace("]", "")

print(df.head())
print(df.shape)
print(df.columns)