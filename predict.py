import joblib
import pandas as pd

model = joblib.load("model.pkl")

# Use same feature names as training
sample = pd.DataFrame([{
    "Type": 1,
    "Air_temperature_K": 298.1,
    "Process_temperature_K": 308.6,
    "Rotational_speed_rpm": 1550,
    "Torque_Nm": 40,
    "Tool_wear_min": 120
}])

prediction = model.predict(sample)

if prediction[0] == 1:
    print("⚠ Machine FAILURE risk")
else:
    print("✅ Machine is SAFE")