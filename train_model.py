import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib

model = joblib.load("model.pkl")

features = ["Type","Air_temp","Process_temp","Speed","Torque","Tool_wear"]
importance = model.feature_importances_

plt.figure(figsize=(8,5))
plt.bar(features, importance)
plt.title("Feature Importance - Predictive Maintenance")
plt.xticks(rotation=45)

plt.savefig("static/feature.png")
plt.close()
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv(r"dataset\predictive_maintenance.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.replace("[", "").str.replace("]", "")

# Convert categorical column (Type)
df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

# Features and target
X = df[[
    "Type",
    "Air_temperature_K",
    "Process_temperature_K",
    "Rotational_speed_rpm",
    "Torque_Nm",
    "Tool_wear_min"
]]

y = df["Machine_failure"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))


import joblib

joblib.dump(model, "model.pkl")
print("Model saved successfully!")