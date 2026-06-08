import os
import pandas as pd
import matplotlib.pyplot as plt

# Create folder if not exists
os.makedirs("static", exist_ok=True)

df = pd.read_csv("dataset/predictive_maintenance.csv")

counts = df["Machine failure"].value_counts()

plt.figure(figsize=(6,4))
plt.bar(["Safe (0)", "Failure (1)"], counts.values)

plt.title("Failure vs Safe Machines")
plt.ylabel("Count")

plt.savefig("static/failure_stats.png")
plt.close()

print("Chart saved successfully!")